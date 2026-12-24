//! Exact monotone priority-queue executors (`Heap4`, `Dial2`, `Radix16`, `Radix2`)
//! with selectable `Scalar`, `Swar`, `SwarPipe`, and `Simd128` primitives.
//!
//! All `core::arch` intrinsics from `bpath-0.2.1` are replaced with portable
//! `core::simd` (`f64x2`, `u32x4`, `f64x4`, `mask64x4`) so Rattle's `-O3`
//! backend lowers them cleanly.

use alloc::vec::Vec;
use core::cmp::Ordering;
use core::simd::prelude::{f64x2, SimdFloat, SimdPartialEq};

pub(crate) const DIAL_RING_CAP: usize = 1 << 20;
pub(crate) const DIAL_MIN_RING: usize = 64;
pub(crate) const DIAL_SCALE_DEFAULT: u64 = 1000;

pub(crate) const K_SCALAR: u8 = 0;
pub(crate) const K_SWAR: u8 = 1;
pub(crate) const K_SWAR_PIPE: u8 = 2;
pub(crate) const K_SIMD128: u8 = 3;

#[cold]
#[inline(never)]
fn push_grow<T>(v: &mut Vec<T>, item: T) {
    let cur = v.len();
    let add = if cur < 16 { 16 } else { cur };
    v.reserve(add);
    v.push(item);
}

#[inline(always)]
fn fast_vec_push<T>(v: &mut Vec<T>, item: T) {
    match v.push_within_capacity(item) {
        Ok(_) => {}
        Err(item) => push_grow(v, item),
    }
}

#[inline]
pub(crate) fn dial_ring_size_for(max_w: f64, scale: u64) -> Option<usize> {
    let q = max_w * (scale as f64);
    if !q.is_finite() || q < 0.0 || q >= (DIAL_RING_CAP - 1) as f64 {
        return None;
    }
    let need = (q as usize) + 2;
    let mut r = DIAL_MIN_RING;
    while r < need {
        r <<= 1;
    }
    if r <= DIAL_RING_CAP {
        Some(r)
    } else {
        None
    }
}

/// Branchless SWAR IEEE-754 total-order bijection (`f64 -> u64`) for signed finite doubles.
#[inline(always)]
pub(crate) fn f64_to_ord64(x: f64) -> u64 {
    let u = (x + 0.0).to_bits();
    u ^ (((u as i64) >> 63) as u64 | (1u64 << 63))
}

#[inline(always)]
pub(crate) fn ord64_to_f64(o: u64) -> f64 {
    f64::from_bits(o ^ (((!(o as i64)) >> 63) as u64 | (1u64 << 63)))
}

/// IEEE-754 `total_cmp` replacement for Rattle's core library.
#[inline(always)]
pub fn f64_total_cmp(a: f64, b: f64) -> Ordering {
    let mut left = a.to_bits() as i64;
    let mut right = b.to_bits() as i64;
    left ^= (((left >> 63) as u64) >> 1) as i64;
    right ^= (((right >> 63) as u64) >> 1) as i64;
    if left < right {
        Ordering::Less
    } else if left > right {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

// ============================================================================
// Executor 0: 4-ary Comparison Heap (SoA layout)
// ============================================================================

pub(crate) struct Heap4 {
    d: Vec<f64>,
    v: Vec<u32>,
}

impl Default for Heap4 {
    fn default() -> Self {
        Self {
            d: Vec::new(),
            v: Vec::new(),
        }
    }
}

impl Heap4 {
    #[inline]
    pub fn clear(&mut self) {
        self.d.clear();
        self.v.clear();
    }

    #[inline(always)]
    pub fn push(&mut self, dist: f64, node: u32) {
        let mut idx = self.d.len();
        self.d.push(dist);
        self.v.push(node);
        let ds = self.d.as_mut_slice();
        let vs = self.v.as_mut_slice();
        unsafe {
            while idx > 0 {
                let p = (idx - 1) >> 2;
                let pd = *ds.get_unchecked(p);
                if pd <= dist {
                    break;
                }
                *ds.get_unchecked_mut(idx) = pd;
                *vs.get_unchecked_mut(idx) = *vs.get_unchecked(p);
                idx = p;
            }
            *ds.get_unchecked_mut(idx) = dist;
            *vs.get_unchecked_mut(idx) = node;
        }
    }

    #[inline(always)]
    pub fn pop<const K: u8>(&mut self) -> Option<(f64, u32)> {
        if self.d.is_empty() {
            return None;
        }
        let min_d = unsafe { *self.d.as_slice().get_unchecked(0) };
        let min_v = unsafe { *self.v.as_slice().get_unchecked(0) };
        let last_d = match self.d.pop() {
            Some(x) => x,
            None => return None,
        };
        let last_v = match self.v.pop() {
            Some(x) => x,
            None => return None,
        };
        let nlen = self.d.len();
        if nlen > 0 {
            let mut idx = 0usize;
            let ds = self.d.as_mut_slice();
            let vs = self.v.as_mut_slice();
            unsafe {
                while (idx << 2) + 1 < nlen {
                    let c1 = (idx << 2) + 1;
                    let (best, best_d) = if c1 + 3 < nlen {
                        if K == K_SCALAR {
                            let mut b = c1;
                            let mut bd = *ds.get_unchecked(c1);
                            let d1 = *ds.get_unchecked(c1 + 1);
                            if d1 < bd {
                                bd = d1;
                                b = c1 + 1;
                            }
                            let d2 = *ds.get_unchecked(c1 + 2);
                            if d2 < bd {
                                bd = d2;
                                b = c1 + 2;
                            }
                            let d3 = *ds.get_unchecked(c1 + 3);
                            if d3 < bd {
                                bd = d3;
                                b = c1 + 3;
                            }
                            (b, bd)
                        } else if K == K_SIMD128 {
                            Self::min4_simd128(&ds[c1..c1 + 4], c1)
                        } else {
                            let d0 = *ds.get_unchecked(c1);
                            let d1 = *ds.get_unchecked(c1 + 1);
                            let d2 = *ds.get_unchecked(c1 + 2);
                            let d3 = *ds.get_unchecked(c1 + 3);
                            let (b01, m01) = if d1 < d0 { (c1 + 1, d1) } else { (c1, d0) };
                            let (b23, m23) = if d3 < d2 { (c1 + 3, d3) } else { (c1 + 2, d2) };
                            if m23 < m01 {
                                (b23, m23)
                            } else {
                                (b01, m01)
                            }
                        }
                    } else {
                        let mut b = c1;
                        let mut bd = *ds.get_unchecked(c1);
                        let mut j = c1 + 1;
                        while j < nlen {
                            let cd = *ds.get_unchecked(j);
                            if cd < bd {
                                bd = cd;
                                b = j;
                            }
                            j += 1;
                        }
                        (b, bd)
                    };
                    if last_d <= best_d {
                        break;
                    }
                    *ds.get_unchecked_mut(idx) = best_d;
                    *vs.get_unchecked_mut(idx) = *vs.get_unchecked(best);
                    idx = best;
                }
                *ds.get_unchecked_mut(idx) = last_d;
                *vs.get_unchecked_mut(idx) = last_v;
            }
        }
        Some((min_d, min_v))
    }

    #[inline(always)]
    fn min4_simd128(slice: &[f64], c1: usize) -> (usize, f64) {
        let v01 = f64x2::from_slice(&slice[0..2]);
        let v23 = f64x2::from_slice(&slice[2..4]);
        let m02 = v01.simd_min(v23);
        let pair = m02.to_array();
        let min_val = if pair[1] < pair[0] { pair[1] } else { pair[0] };
        let bcast = f64x2::splat(min_val);
        let mask = (v01.simd_eq(bcast).to_bitmask() as u32)
            | ((v23.simd_eq(bcast).to_bitmask() as u32) << 2);
        let off = (mask.trailing_zeros() as usize) & 3;
        (c1 + off, min_val)
    }
}

// ============================================================================
// Executor 1: Free-List Circular Dial Ring + 3-Level SWAR Occupancy Bitmap
// ============================================================================

pub(crate) struct Dial2 {
    ring_size: usize,
    ring_mask: usize,
    occ0_words: usize,
    occ1_words: usize,
    occ0: Vec<u64>,
    occ1: [u64; 256],
    occ2: [u64; 4],
    bucket_head: Vec<u32>,
    bucket_q: Vec<u64>,
    /// Packed `(next_u32 << 32) | node_u32`; slot 0 is NIL sentinel.
    pushes: Vec<u64>,
    push_cnt: u32,
    free_head: u32,
    pub(crate) live: u32,
    pub(crate) cur_q: u64,
}

impl Default for Dial2 {
    fn default() -> Self {
        Self {
            ring_size: 0,
            ring_mask: 0,
            occ0_words: 0,
            occ1_words: 0,
            occ0: Vec::new(),
            occ1: [0; 256],
            occ2: [0; 4],
            bucket_head: Vec::new(),
            bucket_q: Vec::new(),
            pushes: Vec::new(),
            push_cnt: 1,
            free_head: 0,
            live: 0,
            cur_q: 0,
        }
    }
}

impl Dial2 {
    pub fn prepare(&mut self, ring_size: usize, init_reserve: usize) {
        debug_assert!(ring_size >= DIAL_MIN_RING && (ring_size & (ring_size - 1)) == 0);
        if self.live != 0 || (self.occ2[0] | self.occ2[1] | self.occ2[2] | self.occ2[3]) != 0 {
            self.cleanup();
        }
        let need_occ0 = ring_size >> 6;
        if self.bucket_head.len() < ring_size {
            self.bucket_head.resize(ring_size, 0);
            self.bucket_q.resize(ring_size, 0);
            self.occ0.resize(need_occ0, 0);
        }
        let base = if init_reserve < 256 { 256 } else { init_reserve };
        let want = base + 1;
        if self.pushes.is_empty() {
            self.pushes = Vec::with_capacity(want);
            self.pushes.push(0); // index 0 = NIL
        } else if self.pushes.capacity() < want {
            self.pushes.reserve(want - self.pushes.len());
        }
        self.ring_size = ring_size;
        self.ring_mask = ring_size - 1;
        self.occ0_words = need_occ0;
        self.occ1_words = (need_occ0 + 63) >> 6;
        self.push_cnt = 1;
        self.free_head = 0;
        self.live = 0;
        self.pushes.truncate(1);
    }

    /// O(occupied buckets) cleanup after an early-stopped query; zero `O(R)` memset.
    pub fn cleanup(&mut self) {
        let mut g2 = 0usize;
        while g2 < 4 {
            let mut m2 = self.occ2[g2];
            self.occ2[g2] = 0;
            while m2 != 0 {
                let b2 = m2.trailing_zeros() as usize;
                m2 &= m2 - 1;
                let w1_idx = (g2 << 6) | b2;
                let mut m1 = self.occ1[w1_idx];
                self.occ1[w1_idx] = 0;
                while m1 != 0 {
                    let b1 = m1.trailing_zeros() as usize;
                    m1 &= m1 - 1;
                    let w0_idx = (w1_idx << 6) | b1;
                    if w0_idx < self.occ0.len() {
                        let mut m0 = self.occ0[w0_idx];
                        self.occ0[w0_idx] = 0;
                        while m0 != 0 {
                            let b0 = m0.trailing_zeros() as usize;
                            m0 &= m0 - 1;
                            let slot = (w0_idx << 6) | b0;
                            if slot < self.bucket_head.len() {
                                self.bucket_head[slot] = 0;
                            }
                        }
                    }
                }
            }
            g2 += 1;
        }
        self.live = 0;
        self.free_head = 0;
        self.push_cnt = 1;
        if !self.pushes.is_empty() {
            self.pushes.truncate(1);
        }
    }

    #[inline(always)]
    pub fn ring_mask(&self) -> usize {
        self.ring_mask
    }

    /// Push `(node, q)` returning `false` on ring window overflow.
    #[inline(always)]
    pub fn try_push(&mut self, node: u32, q: u64) -> bool {
        if q < self.cur_q || q - self.cur_q > self.ring_mask as u64 {
            return false;
        }
        self.push_unchecked(node, q);
        true
    }

    #[inline(always)]
    pub fn push_unchecked(&mut self, node: u32, q: u64) {
        let b = (q as usize) & self.ring_mask;
        unsafe {
            let prev = *self.bucket_head.as_slice().get_unchecked(b);
            let packed = ((prev as u64) << 32) | (node as u64);
            let idx = if self.free_head != 0 {
                let fh = self.free_head;
                let entry = *self.pushes.as_slice().get_unchecked(fh as usize);
                self.free_head = (entry >> 32) as u32;
                *self.pushes.as_mut_slice().get_unchecked_mut(fh as usize) = packed;
                fh
            } else {
                let id = self.push_cnt;
                self.push_cnt = id + 1;
                fast_vec_push(&mut self.pushes, packed);
                id
            };
            if prev == 0 {
                *self.bucket_q.as_mut_slice().get_unchecked_mut(b) = q;
                let w0 = b >> 6;
                *self.occ0.as_mut_slice().get_unchecked_mut(w0) |= 1u64 << (b & 63);
                let w1 = w0 >> 6;
                self.occ1[w1] |= 1u64 << (w0 & 63);
                self.occ2[w1 >> 6] |= 1u64 << (w1 & 63);
            }
            *self.bucket_head.as_mut_slice().get_unchecked_mut(b) = idx;
            self.live += 1;
        }
    }

    #[inline(always)]
    pub fn pop_slot(&mut self, b: usize) -> Option<u32> {
        unsafe {
            let p = *self.bucket_head.as_slice().get_unchecked(b);
            if p == 0 {
                return None;
            }
            let entry = *self.pushes.as_slice().get_unchecked(p as usize);
            *self.bucket_head.as_mut_slice().get_unchecked_mut(b) = (entry >> 32) as u32;
            *self.pushes.as_mut_slice().get_unchecked_mut(p as usize) =
                (self.free_head as u64) << 32;
            self.free_head = p;
            self.live -= 1;
            Some(entry as u32)
        }
    }

    #[inline(always)]
    pub fn clear_slot_occ(&mut self, b: usize) {
        unsafe {
            let w0 = b >> 6;
            let m0 = *self.occ0.as_slice().get_unchecked(w0) & !(1u64 << (b & 63));
            *self.occ0.as_mut_slice().get_unchecked_mut(w0) = m0;
            if m0 == 0 {
                let w1 = w0 >> 6;
                let m1 = self.occ1[w1] & !(1u64 << (w0 & 63));
                self.occ1[w1] = m1;
                if m1 == 0 {
                    self.occ2[w1 >> 6] &= !(1u64 << (w1 & 63));
                }
            }
        }
    }

    #[inline(always)]
    pub fn next_occupied_q<const K: u8>(&self, b: usize) -> Option<u64> {
        if self.live == 0 {
            return None;
        }
        let bit = b & 63;
        let w0_idx = b >> 6;
        let rem0 = if bit < 63 {
            unsafe { *self.occ0.as_slice().get_unchecked(w0_idx) & (!0u64 << (bit + 1)) }
        } else {
            0
        };
        if rem0 != 0 {
            let nb = (w0_idx << 6) | (rem0.trailing_zeros() as usize);
            return Some(unsafe { *self.bucket_q.as_slice().get_unchecked(nb) });
        }

        if K != K_SCALAR && self.occ1_words == 1 {
            let o1 = self.occ1[0];
            if o1 == 0 {
                return None;
            }
            let hi = if w0_idx < 63 {
                o1 & (!0u64 << (w0_idx + 1))
            } else {
                0
            };
            let next_w0 = (if hi != 0 { hi } else { o1 }).trailing_zeros() as usize;
            let ww = unsafe { *self.occ0.as_slice().get_unchecked(next_w0) };
            let nb = (next_w0 << 6) | (ww.trailing_zeros() as usize);
            return Some(unsafe { *self.bucket_q.as_slice().get_unchecked(nb) });
        }

        if K == K_SCALAR {
            let w1 = w0_idx >> 6;
            let b1 = w0_idx & 63;
            let nw1 = self.occ1_words;
            let mut turn = 0usize;
            while turn <= nw1 {
                let mut j = w1 + turn;
                if j >= nw1 {
                    j -= nw1;
                }
                let mut s = self.occ1[j];
                if turn == 0 {
                    s = if b1 < 63 { s & (!0u64 << (b1 + 1)) } else { 0 };
                }
                if s != 0 {
                    let wi = (j << 6) | (s.trailing_zeros() as usize);
                    let ww = unsafe { *self.occ0.as_slice().get_unchecked(wi) };
                    let nb = (wi << 6) | (ww.trailing_zeros() as usize);
                    return Some(unsafe { *self.bucket_q.as_slice().get_unchecked(nb) });
                }
                turn += 1;
            }
            None
        } else {
            let w1 = w0_idx >> 6;
            let b1 = w0_idx & 63;
            let rem1 = if b1 < 63 {
                self.occ1[w1] & (!0u64 << (b1 + 1))
            } else {
                0
            };
            if rem1 != 0 {
                let wi = (w1 << 6) | (rem1.trailing_zeros() as usize);
                let ww = unsafe { *self.occ0.as_slice().get_unchecked(wi) };
                let nb = (wi << 6) | (ww.trailing_zeros() as usize);
                return Some(unsafe { *self.bucket_q.as_slice().get_unchecked(nb) });
            }
            let g2 = w1 >> 6;
            let b2 = w1 & 63;
            let rem2 = if b2 < 63 {
                self.occ2[g2] & (!0u64 << (b2 + 1))
            } else {
                0
            };
            let target_w1 = if rem2 != 0 {
                (g2 << 6) | (rem2.trailing_zeros() as usize)
            } else {
                let mut found_g: Option<usize> = None;
                let mut step = 1usize;
                while step <= 4 {
                    let ng = (g2 + step) & 3;
                    if self.occ2[ng] != 0 {
                        found_g = Some((ng << 6) | (self.occ2[ng].trailing_zeros() as usize));
                        break;
                    }
                    step += 1;
                }
                match found_g {
                    Some(tw1) => tw1,
                    None => (g2 << 6) | (self.occ2[g2].trailing_zeros() as usize),
                }
            };
            let s1 = self.occ1[target_w1];
            if s1 == 0 {
                return None;
            }
            let wi = (target_w1 << 6) | (s1.trailing_zeros() as usize);
            let ww = unsafe { *self.occ0.as_slice().get_unchecked(wi) };
            let nb = (wi << 6) | (ww.trailing_zeros() as usize);
            Some(unsafe { *self.bucket_q.as_slice().get_unchecked(nb) })
        }
    }
}

// ============================================================================
// Executors 2 & 3: Base-16 and Base-2 IEEE-754 Monotone Radix Heaps
// ============================================================================
//
// Uses `core::mem::take(&mut self.buckets[bidx])` during compaction so re-bucketing
// back into `bidx` is safe without raw-pointer aliasing or `set_len(0)` before reads.

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RadixEnt {
    pub key: u64,
    pub v: u32,
}

pub(crate) struct Radix16 {
    pub last: u64,
    occ: [u64; 4],
    b0: Vec<RadixEnt>,
    buckets: Vec<Vec<RadixEnt>>,
}

impl Default for Radix16 {
    fn default() -> Self {
        let mut buckets = Vec::with_capacity(256);
        let mut i = 0usize;
        while i < 256 {
            buckets.push(Vec::new());
            i += 1;
        }
        Self {
            last: 0,
            occ: [0; 4],
            b0: Vec::new(),
            buckets,
        }
    }
}

impl Radix16 {
    pub fn clear(&mut self, init_last: u64) {
        self.b0.clear();
        let mut w = 0usize;
        while w < 4 {
            let mut m = self.occ[w];
            self.occ[w] = 0;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                self.buckets[(w << 6) | bit].clear();
            }
            w += 1;
        }
        self.last = init_last;
    }

    #[inline(always)]
    pub fn push(&mut self, key: u64, v: u32) {
        debug_assert!(key >= self.last);
        let e = RadixEnt { key, v };
        if key == self.last {
            fast_vec_push(&mut self.b0, e);
            return;
        }
        let bsr = 63 - (key ^ self.last).leading_zeros();
        let lvl = ((bsr >> 2) as usize) & 15;
        let dig = ((key >> (lvl << 2)) & 0xF) as usize;
        let bidx = (lvl << 4) | dig;
        self.occ[bidx >> 6] |= 1u64 << (bidx & 63);
        unsafe {
            fast_vec_push(self.buckets.as_mut_slice().get_unchecked_mut(bidx), e);
        }
    }

    #[inline(always)]
    fn pop_next_bucket_idx(&mut self) -> Option<usize> {
        if self.occ[0] != 0 {
            let b = self.occ[0].trailing_zeros() as usize;
            self.occ[0] &= self.occ[0] - 1;
            return Some(b);
        }
        if self.occ[1] != 0 {
            let b = self.occ[1].trailing_zeros() as usize;
            self.occ[1] &= self.occ[1] - 1;
            return Some(64 | b);
        }
        if self.occ[2] != 0 {
            let b = self.occ[2].trailing_zeros() as usize;
            self.occ[2] &= self.occ[2] - 1;
            return Some(128 | b);
        }
        if self.occ[3] != 0 {
            let b = self.occ[3].trailing_zeros() as usize;
            self.occ[3] &= self.occ[3] - 1;
            return Some(192 | b);
        }
        None
    }

    #[inline(always)]
    pub fn pop_live<const K: u8>(
        &mut self,
        mut cur_key_of: impl FnMut(u32) -> u64,
    ) -> Option<(u64, u32)> {
        while let Some(e) = self.b0.pop() {
            if e.key == cur_key_of(e.v) {
                return Some((e.key, e.v));
            }
        }
        while let Some(bidx) = self.pop_next_bucket_idx() {
            let len = unsafe { self.buckets.as_slice().get_unchecked(bidx).len() };
            if len == 0 {
                continue;
            }
            if len == 1 {
                let maybe = unsafe { self.buckets.as_mut_slice().get_unchecked_mut(bidx).pop() };
                if let Some(e) = maybe {
                    if e.key == cur_key_of(e.v) {
                        self.last = e.key;
                        return Some((e.key, e.v));
                    }
                }
                continue;
            }
            let mut bk = core::mem::take(unsafe { self.buckets.as_mut_slice().get_unchecked_mut(bidx) });
            let bks = bk.as_mut_slice();
            let mut min_k = u64::MAX;
            let mut max_k = 0u64;
            let mut min_idx = 0usize;
            let mut live = 0usize;
            let mut i = 0usize;
            unsafe {
                if K == K_SWAR_PIPE || K == K_SIMD128 {
                    while i + 2 <= len {
                        let e0 = *bks.get_unchecked(i);
                        let e1 = *bks.get_unchecked(i + 1);
                        let k0 = cur_key_of(e0.v);
                        let k1 = cur_key_of(e1.v);
                        if e0.key == k0 {
                            *bks.get_unchecked_mut(live) = e0;
                            if e0.key < min_k {
                                min_k = e0.key;
                                min_idx = live;
                            }
                            if e0.key > max_k {
                                max_k = e0.key;
                            }
                            live += 1;
                        }
                        if e1.key == k1 {
                            *bks.get_unchecked_mut(live) = e1;
                            if e1.key < min_k {
                                min_k = e1.key;
                                min_idx = live;
                            }
                            if e1.key > max_k {
                                max_k = e1.key;
                            }
                            live += 1;
                        }
                        i += 2;
                    }
                }
                while i < len {
                    let e = *bks.get_unchecked(i);
                    if e.key == cur_key_of(e.v) {
                        *bks.get_unchecked_mut(live) = e;
                        if e.key < min_k {
                            min_k = e.key;
                            min_idx = live;
                        }
                        if e.key > max_k {
                            max_k = e.key;
                        }
                        live += 1;
                    }
                    i += 1;
                }
            }
            if live == 0 {
                bk.clear();
                self.buckets[bidx] = bk;
                continue;
            }
            self.last = min_k;
            let chosen_v = unsafe { (*bks.get_unchecked(min_idx)).v };
            if live > 1 {
                let rem = live - 1;
                unsafe {
                    *bks.get_unchecked_mut(min_idx) = *bks.get_unchecked(rem);
                }
                if min_k == max_k {
                    self.b0.extend_from_slice(&bks[..rem]);
                } else {
                    let mut j = 0usize;
                    while j < rem {
                        let e = unsafe { *bks.get_unchecked(j) };
                        if e.key == min_k {
                            fast_vec_push(&mut self.b0, e);
                        } else {
                            let bsr = 63 - (e.key ^ min_k).leading_zeros();
                            let lvl = ((bsr >> 2) as usize) & 15;
                            let dig = ((e.key >> (lvl << 2)) & 0xF) as usize;
                            let nb = (lvl << 4) | dig;
                            self.occ[nb >> 6] |= 1u64 << (nb & 63);
                            unsafe {
                                fast_vec_push(
                                    self.buckets.as_mut_slice().get_unchecked_mut(nb),
                                    e,
                                );
                            }
                        }
                        j += 1;
                    }
                }
            }
            bk.clear();
            if self.buckets[bidx].is_empty() {
                self.buckets[bidx] = bk;
            }
            return Some((min_k, chosen_v));
        }
        None
    }
}

pub(crate) struct Radix2 {
    pub last: u64,
    nonempty: u64,
    b0: Vec<RadixEnt>,
    buckets: Vec<Vec<RadixEnt>>,
}

impl Default for Radix2 {
    fn default() -> Self {
        let mut buckets = Vec::with_capacity(64);
        let mut i = 0usize;
        while i < 64 {
            buckets.push(Vec::new());
            i += 1;
        }
        Self {
            last: 0,
            nonempty: 0,
            b0: Vec::new(),
            buckets,
        }
    }
}

impl Radix2 {
    pub fn clear(&mut self, init_last: u64) {
        self.b0.clear();
        let mut m = self.nonempty;
        self.nonempty = 0;
        while m != 0 {
            let bit = m.trailing_zeros() as usize;
            m &= m - 1;
            self.buckets[bit].clear();
        }
        self.last = init_last;
    }

    #[inline(always)]
    pub fn push(&mut self, key: u64, v: u32) {
        debug_assert!(key >= self.last);
        let e = RadixEnt { key, v };
        if key == self.last {
            fast_vec_push(&mut self.b0, e);
            return;
        }
        let bit = ((63 - (key ^ self.last).leading_zeros()) as usize) & 63;
        self.nonempty |= 1u64 << bit;
        unsafe {
            fast_vec_push(self.buckets.as_mut_slice().get_unchecked_mut(bit), e);
        }
    }

    #[inline(always)]
    pub fn pop_live<const K: u8>(
        &mut self,
        mut cur_key_of: impl FnMut(u32) -> u64,
    ) -> Option<(u64, u32)> {
        while let Some(e) = self.b0.pop() {
            if e.key == cur_key_of(e.v) {
                return Some((e.key, e.v));
            }
        }
        while self.nonempty != 0 {
            let bidx = self.nonempty.trailing_zeros() as usize;
            self.nonempty &= self.nonempty - 1;
            let len = unsafe { self.buckets.as_slice().get_unchecked(bidx).len() };
            if len == 0 {
                continue;
            }
            if len == 1 {
                let maybe = unsafe { self.buckets.as_mut_slice().get_unchecked_mut(bidx).pop() };
                if let Some(e) = maybe {
                    if e.key == cur_key_of(e.v) {
                        self.last = e.key;
                        return Some((e.key, e.v));
                    }
                }
                continue;
            }
            let mut bk = core::mem::take(unsafe { self.buckets.as_mut_slice().get_unchecked_mut(bidx) });
            let bks = bk.as_mut_slice();
            let mut min_k = u64::MAX;
            let mut max_k = 0u64;
            let mut min_idx = 0usize;
            let mut live = 0usize;
            let mut i = 0usize;
            unsafe {
                while i < len {
                    let e = *bks.get_unchecked(i);
                    if e.key == cur_key_of(e.v) {
                        *bks.get_unchecked_mut(live) = e;
                        if e.key < min_k {
                            min_k = e.key;
                            min_idx = live;
                        }
                        if e.key > max_k {
                            max_k = e.key;
                        }
                        live += 1;
                    }
                    i += 1;
                }
            }
            if live == 0 {
                bk.clear();
                self.buckets[bidx] = bk;
                continue;
            }
            self.last = min_k;
            let chosen_v = unsafe { (*bks.get_unchecked(min_idx)).v };
            if live > 1 {
                let rem = live - 1;
                unsafe {
                    *bks.get_unchecked_mut(min_idx) = *bks.get_unchecked(rem);
                }
                if min_k == max_k {
                    self.b0.extend_from_slice(&bks[..rem]);
                } else {
                    let mut j = 0usize;
                    while j < rem {
                        let e = unsafe { *bks.get_unchecked(j) };
                        if e.key == min_k {
                            fast_vec_push(&mut self.b0, e);
                        } else {
                            let bit = ((63 - (e.key ^ min_k).leading_zeros()) as usize) & 63;
                            self.nonempty |= 1u64 << bit;
                            unsafe {
                                fast_vec_push(
                                    self.buckets.as_mut_slice().get_unchecked_mut(bit),
                                    e,
                                );
                            }
                        }
                        j += 1;
                    }
                }
            }
            bk.clear();
            if self.buckets[bidx].is_empty() {
                self.buckets[bidx] = bk;
            }
            return Some((min_k, chosen_v));
        }
        None
    }
}
