use crate::error::BpathError;
use crate::graph::{is_exact_int, CsrGraph, NO_NODE};
use crate::queue::{f64_to_ord64, ord64_to_f64, K_SCALAR, K_SIMD128, K_SWAR, K_SWAR_PIPE};
use crate::workspace::{SparseBuffers, Workspace};
use alloc::vec;
use alloc::vec::Vec;
use core::simd::prelude::{f64x4, mask64x4, u32x4, Select, SimdPartialEq, SimdUint};

const SMALL_N_CUTOFF: u32 = 2048;
const SMALL_K_CUTOFF: u32 = 64;
const RADIX2_N_CUTOFF: u32 = 2_000_000;
const TWO_POW_50: f64 = 1_125_899_906_842_624.0;
const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0;

#[inline(always)]
fn clamp_usize(x: usize, lo: usize, hi: usize) -> usize {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Executor {
    Auto,
    Heap4,
    Dial2,
    Radix16,
    Radix2,
}

impl Default for Executor {
    fn default() -> Self {
        Self::Auto
    }
}

impl Executor {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Heap4 => "heap4",
            Self::Dial2 => "dial2",
            Self::Radix16 => "radix16",
            Self::Radix2 => "radix2",
        }
    }
}

/// Low-level execution kernel strategy (portable `core::simd`, zero `core::arch`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    Auto,
    Scalar,
    Swar,
    SwarPipe,
    Simd128,
}

impl Default for Kernel {
    fn default() -> Self {
        Self::Auto
    }
}

impl Kernel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Scalar => "scalar",
            Self::Swar => "swar",
            Self::SwarPipe => "swar-pipe",
            Self::Simd128 => "simd128",
        }
    }

    #[inline(always)]
    fn resolve(self) -> u8 {
        match self {
            Self::Scalar => K_SCALAR,
            Self::Swar => K_SWAR,
            Self::SwarPipe => K_SWAR_PIPE,
            Self::Simd128 | Self::Auto => K_SIMD128,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundMode {
    Inclusive,
    Exclusive,
}

impl Default for BoundMode {
    fn default() -> Self {
        Self::Inclusive
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetStop {
    None,
    Any,
    All,
}

impl Default for TargetStop {
    fn default() -> Self {
        Self::None
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Options<'a> {
    pub budget: f64,
    pub bound_mode: BoundMode,
    pub max_settled: u32,
    pub targets: &'a [u32],
    pub target_stop: TargetStop,
    pub executor: Executor,
    pub kernel: Kernel,
}

impl Default for Options<'static> {
    fn default() -> Self {
        Self {
            budget: f64::INFINITY,
            bound_mode: BoundMode::Inclusive,
            max_settled: 0,
            targets: &[],
            target_stop: TargetStop::None,
            executor: Executor::Auto,
            kernel: Kernel::Auto,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolveResult {
    pub settled_count: u32,
    pub boundary: f64,
    pub executor_used: Executor,
    pub early_stopped: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SettledEntry {
    pub v: u32,
    pub pr: u32,
    pub root: u32,
    pub d: f64,
}

#[inline(always)]
fn in_budget(x: f64, budget: f64, bounded: bool, exclusive: bool) -> bool {
    !bounded || if exclusive { x < budget } else { x <= budget }
}

#[inline(always)]
fn canon_zero(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x
    }
}

#[inline(always)]
fn label_quant_ok(x: f64, scale: u64) -> bool {
    let q = x * (scale as f64) + 0.5;
    q >= 0.0 && q < TWO_POW_64
}

#[inline(always)]
fn mk_res(
    settled_count: u32,
    boundary: f64,
    executor_used: Executor,
    early_stopped: bool,
) -> SolveResult {
    SolveResult {
        settled_count,
        boundary,
        executor_used,
        early_stopped,
    }
}

struct Cfg {
    exec: Executor,
    kernel_id: u8,
    ring_size: usize,
    scale: u64,
    dial_exact_u32: bool,
    min_seed_d: f64,
    any_neg_seed: bool,
    bounded: bool,
    exclusive: bool,
    remaining_targets: u32,
    tgt_gen: u32,
}

fn validate_and_select(
    ws: &mut Workspace,
    g: &CsrGraph,
    seeds: &[u32],
    seed_d: Option<&[f64]>,
    opts: &Options<'_>,
    is_sparse: bool,
) -> Result<Cfg, BpathError> {
    if seeds.is_empty() {
        return Err(BpathError::NoSeeds);
    }
    if opts.budget.is_nan() {
        return Err(BpathError::BadBudget);
    }
    if let Some(sd) = seed_d {
        if sd.len() != seeds.len() {
            return Err(BpathError::InvalidSeedPotentials);
        }
    }

    let n = g.num_nodes();
    ws.ensure_capacity(n as usize);

    let mut min_seed_d = f64::INFINITY;
    let mut max_seed_d = 0.0_f64;
    let mut any_neg_seed = false;
    let mut all_int_seeds = true;
    let mut dial_seeds_ok = g.dial_ring_ok;
    let scale = g.dial_scale;

    if seeds.len() == 1 {
        let s = seeds[0];
        if s >= n {
            return Err(BpathError::BadSource(s));
        }
        let d0 = match seed_d {
            Some(sd) => sd[0],
            None => 0.0,
        };
        if d0.is_nan() || d0 == f64::NEG_INFINITY {
            return Err(BpathError::InvalidSeedPotentials);
        }
        if d0.is_finite() {
            min_seed_d = d0;
            if d0 > max_seed_d {
                max_seed_d = d0;
            }
            if d0 < 0.0 {
                any_neg_seed = true;
                dial_seeds_ok = false;
                all_int_seeds = false;
            } else {
                all_int_seeds = is_exact_int(d0);
                if dial_seeds_ok && !label_quant_ok(d0, scale) {
                    dial_seeds_ok = false;
                }
            }
        }
    } else {
        let sgen = ws.seed.next(n as usize);
        let mut i = 0usize;
        while i < seeds.len() {
            let s = seeds[i];
            if s >= n {
                return Err(BpathError::BadSource(s));
            }
            let si = s as usize;
            if ws.seed.stamp[si] == sgen {
                return Err(BpathError::DuplicateSeed(s));
            }
            ws.seed.stamp[si] = sgen;
            let d0 = match seed_d {
                Some(sd) => sd[i],
                None => 0.0,
            };
            if d0.is_nan() || d0 == f64::NEG_INFINITY {
                return Err(BpathError::InvalidSeedPotentials);
            }
            if d0.is_finite() {
                if d0 < min_seed_d {
                    min_seed_d = d0;
                }
                if d0 > max_seed_d {
                    max_seed_d = d0;
                }
                if d0 < 0.0 {
                    any_neg_seed = true;
                    dial_seeds_ok = false;
                    all_int_seeds = false;
                } else {
                    all_int_seeds = all_int_seeds && is_exact_int(d0);
                    if dial_seeds_ok && !label_quant_ok(d0, scale) {
                        dial_seeds_ok = false;
                    }
                }
            }
            i += 1;
        }
    }

    let mut remaining_targets = 0u32;
    let mut tgt_gen = 0u32;
    if !opts.targets.is_empty() && opts.target_stop != TargetStop::None {
        tgt_gen = ws.tgt.next(n as usize);
        let mut i = 0usize;
        while i < opts.targets.len() {
            let t = opts.targets[i];
            if t >= n {
                return Err(BpathError::BadTarget(t));
            }
            let ti = t as usize;
            if ws.tgt.stamp[ti] != tgt_gen {
                ws.tgt.stamp[ti] = tgt_gen;
                remaining_targets += 1;
            }
            i += 1;
        }
    }

    let bounded = opts.budget.is_finite();
    let exclusive = opts.bound_mode == BoundMode::Exclusive;
    let has_stop = opts.max_settled > 0 || remaining_targets > 0;

    let worst_reach = {
        let w = max_seed_d + (n as f64) * g.max_w;
        if bounded && opts.budget < w {
            opts.budget
        } else {
            w
        }
    };
    let prod = worst_reach * (scale as f64);
    if dial_seeds_ok && (!prod.is_finite() || prod >= TWO_POW_50) {
        dial_seeds_ok = false;
    }

    let dial_exact_order = dial_seeds_ok && g.all_int && all_int_seeds && scale == 1;
    let dial_exact_u32 =
        dial_exact_order && !g.nbr_vw.is_empty() && worst_reach < (u32::MAX - 1) as f64;

    let exec = match opts.executor {
        Executor::Heap4 => Executor::Heap4,
        Executor::Radix16 => Executor::Radix16,
        Executor::Radix2 => Executor::Radix2,
        Executor::Dial2 => {
            if dial_seeds_ok && ((!is_sparse && !has_stop) || dial_exact_order) {
                Executor::Dial2
            } else {
                Executor::Radix16
            }
        }
        Executor::Auto => {
            if opts.max_settled > 0 && opts.max_settled <= SMALL_K_CUTOFF {
                Executor::Heap4
            } else if is_sparse || has_stop {
                if dial_exact_order && n > 256 {
                    Executor::Dial2
                } else if n <= SMALL_N_CUTOFF {
                    Executor::Heap4
                } else if n >= RADIX2_N_CUTOFF && g.min_pos_w > 0.0 && g.max_w / g.min_pos_w >= 1e6
                {
                    Executor::Radix2
                } else {
                    Executor::Radix16
                }
            } else if dial_exact_order {
                Executor::Dial2
            } else if n <= SMALL_N_CUTOFF {
                Executor::Heap4
            } else if n >= RADIX2_N_CUTOFF && g.min_pos_w > 0.0 && g.max_w / g.min_pos_w >= 1e6 {
                Executor::Radix2
            } else {
                Executor::Radix16
            }
        }
    };

    Ok(Cfg {
        exec,
        kernel_id: opts.kernel.resolve(),
        ring_size: g.dial_ring_size,
        scale,
        dial_exact_u32,
        min_seed_d,
        any_neg_seed,
        bounded,
        exclusive,
        remaining_targets,
        tgt_gen,
    })
}

// ============================================================================
// Dense / Sparse State Abstraction
// ============================================================================

trait State {
    fn init_seed(&mut self, si: usize, s: u32, d0: f64);
    fn cur_dist(&self, ui: usize) -> f64;
    fn cur_key<const SIGNED: bool>(&self, ui: usize) -> u64;
    fn relax_dist(&self, vi: usize) -> f64;
    fn on_settle(&mut self, u: u32, du: f64);
    fn set_relaxed(&mut self, vi: usize, nd: f64, pr: u32, root: u32);
    fn root_of(&self, ui: usize) -> u32;
}

struct DenseState<'a, const HAS_PR: bool, const HAS_RT: bool> {
    d: &'a mut [f64],
    pr: Option<&'a mut [u32]>,
    rt: Option<&'a mut [u32]>,
}

impl<'a, const HAS_PR: bool, const HAS_RT: bool> State for DenseState<'a, HAS_PR, HAS_RT> {
    #[inline(always)]
    fn init_seed(&mut self, si: usize, s: u32, d0: f64) {
        self.d[si] = d0;
        if HAS_PR {
            if let Some(ref mut p) = self.pr {
                p[si] = NO_NODE;
            }
        }
        if HAS_RT {
            if let Some(ref mut r) = self.rt {
                r[si] = s;
            }
        }
    }

    #[inline(always)]
    fn cur_dist(&self, ui: usize) -> f64 {
        unsafe { *self.d.get_unchecked(ui) }
    }

    #[inline(always)]
    fn cur_key<const SIGNED: bool>(&self, ui: usize) -> u64 {
        let val = unsafe { *self.d.get_unchecked(ui) };
        if SIGNED {
            f64_to_ord64(val)
        } else {
            val.to_bits()
        }
    }

    #[inline(always)]
    fn relax_dist(&self, vi: usize) -> f64 {
        unsafe { *self.d.get_unchecked(vi) }
    }

    #[inline(always)]
    fn on_settle(&mut self, _u: u32, _du: f64) {}

    #[inline(always)]
    fn set_relaxed(&mut self, vi: usize, nd: f64, pr: u32, root: u32) {
        unsafe { *self.d.get_unchecked_mut(vi) = nd };
        if HAS_PR {
            if let Some(ref mut p) = self.pr {
                unsafe { *p.get_unchecked_mut(vi) = pr };
            }
        }
        if HAS_RT {
            if let Some(ref mut r) = self.rt {
                unsafe { *r.get_unchecked_mut(vi) = root };
            }
        }
    }

    #[inline(always)]
    fn root_of(&self, ui: usize) -> u32 {
        if HAS_RT {
            match self.rt {
                Some(ref r) => unsafe { *r.get_unchecked(ui) },
                None => NO_NODE,
            }
        } else {
            NO_NODE
        }
    }
}

struct SparseState<'a> {
    sp: &'a mut SparseBuffers,
    gen: u32,
    out: Option<&'a mut Vec<SettledEntry>>,
}

impl<'a> State for SparseState<'a> {
    #[inline(always)]
    fn init_seed(&mut self, si: usize, s: u32, d0: f64) {
        unsafe {
            *self.sp.stamp.as_mut_slice().get_unchecked_mut(si) = self.gen;
            *self.sp.d.as_mut_slice().get_unchecked_mut(si) = d0;
            *self.sp.pr.as_mut_slice().get_unchecked_mut(si) = NO_NODE;
            *self.sp.root.as_mut_slice().get_unchecked_mut(si) = s;
        }
    }

    #[inline(always)]
    fn cur_dist(&self, ui: usize) -> f64 {
        unsafe {
            if *self.sp.stamp.as_slice().get_unchecked(ui) == self.gen {
                *self.sp.d.as_slice().get_unchecked(ui)
            } else {
                f64::INFINITY
            }
        }
    }

    #[inline(always)]
    fn cur_key<const SIGNED: bool>(&self, ui: usize) -> u64 {
        unsafe {
            if *self.sp.stamp.as_slice().get_unchecked(ui) == self.gen {
                let val = *self.sp.d.as_slice().get_unchecked(ui);
                if SIGNED {
                    f64_to_ord64(val)
                } else {
                    val.to_bits()
                }
            } else {
                enc::<SIGNED>(f64::INFINITY)
            }
        }
    }

    #[inline(always)]
    fn relax_dist(&self, vi: usize) -> f64 {
        unsafe {
            if *self.sp.stamp.as_slice().get_unchecked(vi) == self.gen {
                *self.sp.d.as_slice().get_unchecked(vi)
            } else {
                f64::INFINITY
            }
        }
    }

    #[inline(always)]
    fn on_settle(&mut self, u: u32, du: f64) {
        if let Some(ref mut out) = self.out {
            let ui = u as usize;
            unsafe {
                out.push(SettledEntry {
                    v: u,
                    pr: *self.sp.pr.as_slice().get_unchecked(ui),
                    root: *self.sp.root.as_slice().get_unchecked(ui),
                    d: du,
                });
            }
        }
    }

    #[inline(always)]
    fn set_relaxed(&mut self, vi: usize, nd: f64, pr: u32, root: u32) {
        unsafe {
            *self.sp.stamp.as_mut_slice().get_unchecked_mut(vi) = self.gen;
            *self.sp.d.as_mut_slice().get_unchecked_mut(vi) = nd;
            *self.sp.pr.as_mut_slice().get_unchecked_mut(vi) = pr;
            *self.sp.root.as_mut_slice().get_unchecked_mut(vi) = root;
        }
    }

    #[inline(always)]
    fn root_of(&self, ui: usize) -> u32 {
        unsafe { *self.sp.root.as_slice().get_unchecked(ui) }
    }
}

#[inline(always)]
fn enc<const SIGNED: bool>(x: f64) -> u64 {
    if SIGNED {
        f64_to_ord64(x)
    } else {
        x.to_bits()
    }
}

#[inline(always)]
fn dec<const SIGNED: bool>(k: u64) -> f64 {
    if SIGNED {
        ord64_to_f64(k)
    } else {
        f64::from_bits(k)
    }
}

// ============================================================================
// Pure-u32 Integer Dial2 Dense Fast Path (`Swar`, `SwarPipe`, `Simd128`)
// ============================================================================

#[inline(always)]
fn convert_u32_to_f64_out<const K: u8>(src: &[u32], dst: &mut [f64], n: usize) {
    if K == K_SIMD128 {
        let max_v = u32x4::splat(u32::MAX);
        let inf_v = f64x4::splat(f64::INFINITY);
        let mut i = 0usize;
        while i + 4 <= n {
            let raw = u32x4::from_slice(&src[i..i + 4]);
            let is_inf = raw.simd_eq(max_v);
            let floats: f64x4 = raw.cast::<f64>();
            let inf_mask = mask64x4::from_bitmask(is_inf.to_bitmask());
            let out = inf_mask.select(inf_v, floats);
            out.copy_to_slice(&mut dst[i..i + 4]);
            i += 4;
        }
        while i < n {
            let s = src[i];
            dst[i] = if s == u32::MAX {
                f64::INFINITY
            } else {
                s as f64
            };
            i += 1;
        }
        return;
    }

    let mut i = 0usize;
    while i < n {
        let s = src[i];
        dst[i] = if s == u32::MAX {
            f64::INFINITY
        } else {
            s as f64
        };
        i += 1;
    }
}

fn run_dial_u32_dense<const K: u8, const HAS_PR: bool, const HAS_RT: bool>(
    ws: &mut Workspace,
    g: &CsrGraph,
    seeds: &[u32],
    seed_d: Option<&[f64]>,
    cfg: &Cfg,
    d_out: &mut [f64],
    mut pr_out: Option<&mut [u32]>,
    mut root_out: Option<&mut [u32]>,
) -> SolveResult {
    let n = g.num_nodes() as usize;
    if ws.dist_u32.len() < n {
        ws.dist_u32.resize(n, u32::MAX);
    }
    let dist = &mut ws.dist_u32.as_mut_slice()[..n];
    dist.fill(u32::MAX);
    if HAS_PR {
        if let Some(ref mut pr) = pr_out {
            pr[..n].fill(NO_NODE);
        }
    }
    if HAS_RT {
        if let Some(ref mut rt) = root_out {
            rt[..n].fill(NO_NODE);
        }
    }

    ws.dial2.prepare(cfg.ring_size, clamp_usize(n, 4096, 1 << 18));
    ws.seed_buf.clear();
    let mut i = 0usize;
    while i < seeds.len() {
        let s = seeds[i];
        let d0 = match seed_d {
            Some(sd) => sd[i],
            None => 0.0,
        };
        if d0.is_finite() {
            let q0 = d0 as u32;
            let si = s as usize;
            dist[si] = q0;
            if HAS_RT {
                if let Some(ref mut rt) = root_out {
                    rt[si] = s;
                }
            }
            ws.seed_buf.push((q0 as u64, s));
        }
        i += 1;
    }
    if ws.seed_buf.is_empty() {
        convert_u32_to_f64_out::<K>(dist, d_out, n);
        return mk_res(0, f64::INFINITY, Executor::Dial2, false);
    }
    if ws.seed_buf.len() > 1 {
        ws.seed_buf.as_mut_slice().sort_unstable_by_key(|e| e.0);
    }

    let mut cur = ws.seed_buf[0].0;
    ws.dial2.cur_q = cur;
    let mut si = 0usize;
    while si < ws.seed_buf.len() && ws.seed_buf[si].0 == cur {
        ws.dial2.push_unchecked(ws.seed_buf[si].1, cur);
        si += 1;
    }

    let mask = ws.dial2.ring_mask();
    let mut settled = 0u32;
    let offsets = g.offset.as_slice();
    let nbr_vw = g.nbr_vw.as_slice();

    loop {
        let b = (cur as usize) & mask;
        let du = cur as u32;
        while let Some(u) = ws.dial2.pop_slot(b) {
            let ui = u as usize;
            if unsafe { *dist.get_unchecked(ui) } != du {
                continue;
            }
            settled += 1;
            let rt_u = if HAS_RT {
                match root_out {
                    Some(ref rt) => unsafe { *rt.get_unchecked(ui) },
                    None => NO_NODE,
                }
            } else {
                NO_NODE
            };
            let start = unsafe { *offsets.get_unchecked(ui) as usize };
            let end = unsafe { *offsets.get_unchecked(ui + 1) as usize };
            let mut ei = start;
            if K == K_SWAR_PIPE || K == K_SIMD128 {
                while ei + 2 <= end {
                    unsafe {
                        let vw0 = *nbr_vw.get_unchecked(ei);
                        let vw1 = *nbr_vw.get_unchecked(ei + 1);
                        let v0 = vw0 as u32;
                        let nd0 = du + (vw0 >> 32) as u32;
                        let v1 = vw1 as u32;
                        let nd1 = du + (vw1 >> 32) as u32;
                        let dv0 = *dist.get_unchecked(v0 as usize);
                        let dv1 = *dist.get_unchecked(v1 as usize);
                        if nd0 < dv0 {
                            *dist.get_unchecked_mut(v0 as usize) = nd0;
                            if HAS_PR {
                                if let Some(ref mut pr) = pr_out {
                                    *pr.get_unchecked_mut(v0 as usize) = u;
                                }
                            }
                            if HAS_RT {
                                if let Some(ref mut rt) = root_out {
                                    *rt.get_unchecked_mut(v0 as usize) = rt_u;
                                }
                            }
                            ws.dial2.push_unchecked(v0, nd0 as u64);
                        }
                        let cur_dv1 = if v1 == v0 {
                            *dist.get_unchecked(v1 as usize)
                        } else {
                            dv1
                        };
                        if nd1 < cur_dv1 {
                            *dist.get_unchecked_mut(v1 as usize) = nd1;
                            if HAS_PR {
                                if let Some(ref mut pr) = pr_out {
                                    *pr.get_unchecked_mut(v1 as usize) = u;
                                }
                            }
                            if HAS_RT {
                                if let Some(ref mut rt) = root_out {
                                    *rt.get_unchecked_mut(v1 as usize) = rt_u;
                                }
                            }
                            ws.dial2.push_unchecked(v1, nd1 as u64);
                        }
                    }
                    ei += 2;
                }
            }
            while ei < end {
                unsafe {
                    let vw = *nbr_vw.get_unchecked(ei);
                    let v = vw as u32;
                    let nd = du + (vw >> 32) as u32;
                    if nd < *dist.get_unchecked(v as usize) {
                        *dist.get_unchecked_mut(v as usize) = nd;
                        if HAS_PR {
                            if let Some(ref mut pr) = pr_out {
                                *pr.get_unchecked_mut(v as usize) = u;
                            }
                        }
                        if HAS_RT {
                            if let Some(ref mut rt) = root_out {
                                *rt.get_unchecked_mut(v as usize) = rt_u;
                            }
                        }
                        ws.dial2.push_unchecked(v, nd as u64);
                    }
                }
                ei += 1;
            }
        }

        ws.dial2.clear_slot_occ(b);
        if ws.dial2.live == 0 && si >= ws.seed_buf.len() {
            break;
        }
        let mut nq = match ws.dial2.next_occupied_q::<K>(b) {
            Some(q) => q,
            None => u64::MAX,
        };
        if si < ws.seed_buf.len() && ws.seed_buf[si].0 < nq {
            nq = ws.seed_buf[si].0;
        }
        if nq == u64::MAX {
            break;
        }
        cur = nq;
        ws.dial2.cur_q = cur;
        while si < ws.seed_buf.len() && ws.seed_buf[si].0 <= cur {
            ws.dial2.push_unchecked(ws.seed_buf[si].1, ws.seed_buf[si].0);
            si += 1;
        }
    }

    convert_u32_to_f64_out::<K>(dist, d_out, n);
    mk_res(settled, f64::INFINITY, Executor::Dial2, false)
}

// ============================================================================
// Generalized Monomorphized Engine (Dense & Sparse, All 4 Executors × Kernels)
// ============================================================================

#[inline(always)]
fn relax_edges<S: State, const FAST: bool, const K: u8>(
    state: &mut S,
    g: &CsrGraph,
    u: u32,
    ui: usize,
    du: f64,
    u_root: u32,
    budget: f64,
    bounded: bool,
    exclusive: bool,
    mut push_fn: impl FnMut(f64, u32),
) {
    let offsets = g.offset.as_slice();
    let edges = g.edges.as_slice();
    let start = unsafe { *offsets.get_unchecked(ui) as usize };
    let end = unsafe { *offsets.get_unchecked(ui + 1) as usize };
    let mut i = start;
    if K == K_SWAR_PIPE || K == K_SIMD128 {
        while i + 2 <= end {
            let e0 = unsafe { *edges.get_unchecked(i) };
            let e1 = unsafe { *edges.get_unchecked(i + 1) };
            let v0 = e0.v;
            let nd0 = du + e0.w;
            let v1 = e1.v;
            let nd1 = du + e1.w;
            let dv0 = state.relax_dist(v0 as usize);
            let dv1 = state.relax_dist(v1 as usize);
            if nd0 < dv0 && (FAST || in_budget(nd0, budget, bounded, exclusive)) {
                state.set_relaxed(v0 as usize, nd0, u, u_root);
                push_fn(nd0, v0);
            }
            let cur_dv1 = if v1 == v0 {
                state.relax_dist(v1 as usize)
            } else {
                dv1
            };
            if nd1 < cur_dv1 && (FAST || in_budget(nd1, budget, bounded, exclusive)) {
                state.set_relaxed(v1 as usize, nd1, u, u_root);
                push_fn(nd1, v1);
            }
            i += 2;
        }
    }
    while i < end {
        let e = unsafe { *edges.get_unchecked(i) };
        let nd = du + e.w;
        if nd < state.relax_dist(e.v as usize)
            && (FAST || in_budget(nd, budget, bounded, exclusive))
        {
            state.set_relaxed(e.v as usize, nd, u, u_root);
            push_fn(nd, e.v);
        }
        i += 1;
    }
}

fn run_general<S: State, const SIGNED: bool, const FAST: bool, const K: u8>(
    ws: &mut Workspace,
    state: &mut S,
    g: &CsrGraph,
    seeds: &[u32],
    seed_d: Option<&[f64]>,
    opts: &Options<'_>,
    cfg: &Cfg,
) -> Result<SolveResult, BpathError> {
    let n = g.num_nodes() as usize;
    let mut settled = 0u32;
    let mut last_settled = opts.budget;
    let mut early = false;
    let mut rem_t = cfg.remaining_targets;
    let stop_any = opts.target_stop == TargetStop::Any;
    let has_t = cfg.remaining_targets > 0;

    match cfg.exec {
        Executor::Heap4 => {
            ws.heap4.clear();
            let mut i = 0usize;
            while i < seeds.len() {
                let s = seeds[i];
                let d0 = canon_zero(match seed_d {
                    Some(sd) => sd[i],
                    None => 0.0,
                });
                if d0.is_finite()
                    && (FAST || in_budget(d0, opts.budget, cfg.bounded, cfg.exclusive))
                {
                    state.init_seed(s as usize, s, d0);
                    ws.heap4.push(d0, s);
                }
                i += 1;
            }
            while let Some((du, u)) = ws.heap4.pop::<K>() {
                let ui = u as usize;
                if du != state.cur_dist(ui) {
                    continue;
                }
                if !FAST && !in_budget(du, opts.budget, cfg.bounded, cfg.exclusive) {
                    break;
                }
                state.on_settle(u, du);
                settled += 1;
                last_settled = du;
                if !FAST {
                    if has_t && ws.tgt.stamp[ui] == cfg.tgt_gen {
                        ws.tgt.stamp[ui] = 0;
                        rem_t -= 1;
                        if stop_any || rem_t == 0 {
                            early = true;
                            break;
                        }
                    }
                    if opts.max_settled > 0 && settled >= opts.max_settled {
                        early = true;
                        break;
                    }
                }
                let u_root = state.root_of(ui);
                let heap = &mut ws.heap4;
                relax_edges::<S, FAST, K>(
                    state,
                    g,
                    u,
                    ui,
                    du,
                    u_root,
                    opts.budget,
                    cfg.bounded,
                    cfg.exclusive,
                    |nd, v| heap.push(nd, v),
                );
            }
        }
        Executor::Dial2 => {
            let scale_f = cfg.scale as f64;
            let reserve = if FAST { clamp_usize(n, 4096, 1 << 18) } else { 1024 };
            ws.dial2.prepare(cfg.ring_size, reserve);
            ws.seed_buf.clear();
            let mut i = 0usize;
            while i < seeds.len() {
                let s = seeds[i];
                let d0 = canon_zero(match seed_d {
                    Some(sd) => sd[i],
                    None => 0.0,
                });
                if d0.is_finite()
                    && (FAST || in_budget(d0, opts.budget, cfg.bounded, cfg.exclusive))
                {
                    state.init_seed(s as usize, s, d0);
                    ws.seed_buf.push(((d0 * scale_f + 0.5) as u64, s));
                }
                i += 1;
            }
            if !ws.seed_buf.is_empty() {
                if ws.seed_buf.len() > 1 {
                    ws.seed_buf.as_mut_slice().sort_unstable_by_key(|e| e.0);
                }
                let mut cur = ws.seed_buf[0].0;
                ws.dial2.cur_q = cur;
                let mut si = 0usize;
                let mut overflow = false;
                while si < ws.seed_buf.len() && ws.seed_buf[si].0 == cur {
                    if !ws.dial2.try_push(ws.seed_buf[si].1, cur) {
                        overflow = true;
                        break;
                    }
                    si += 1;
                }
                let mask = ws.dial2.ring_mask();
                let mut stopped_in_ring = overflow;
                while !stopped_in_ring {
                    let b = (cur as usize) & mask;
                    while let Some(u) = ws.dial2.pop_slot(b) {
                        let ui = u as usize;
                        let du = state.cur_dist(ui);
                        if ((du * scale_f + 0.5) as u64) != cur {
                            continue;
                        }
                        if !FAST && !in_budget(du, opts.budget, cfg.bounded, cfg.exclusive) {
                            stopped_in_ring = true;
                            break;
                        }
                        state.on_settle(u, du);
                        settled += 1;
                        last_settled = du;
                        if !FAST {
                            if has_t && ws.tgt.stamp[ui] == cfg.tgt_gen {
                                ws.tgt.stamp[ui] = 0;
                                rem_t -= 1;
                                if stop_any || rem_t == 0 {
                                    early = true;
                                    stopped_in_ring = true;
                                    break;
                                }
                            }
                            if opts.max_settled > 0 && settled >= opts.max_settled {
                                early = true;
                                stopped_in_ring = true;
                                break;
                            }
                        }
                        let u_root = state.root_of(ui);
                        let dial = &mut ws.dial2;
                        relax_edges::<S, FAST, K>(
                            state,
                            g,
                            u,
                            ui,
                            du,
                            u_root,
                            opts.budget,
                            cfg.bounded,
                            cfg.exclusive,
                            |nd, v| {
                                if !dial.try_push(v, (nd * scale_f + 0.5) as u64) {
                                    overflow = true;
                                    stopped_in_ring = true;
                                }
                            },
                        );
                        if stopped_in_ring {
                            break;
                        }
                    }
                    if stopped_in_ring {
                        break;
                    }
                    ws.dial2.clear_slot_occ(b);
                    if ws.dial2.live == 0 && si >= ws.seed_buf.len() {
                        break;
                    }
                    let mut nq = match ws.dial2.next_occupied_q::<K>(b) {
                        Some(q) => q,
                        None => u64::MAX,
                    };
                    if si < ws.seed_buf.len() && ws.seed_buf[si].0 < nq {
                        nq = ws.seed_buf[si].0;
                    }
                    if nq == u64::MAX {
                        break;
                    }
                    cur = nq;
                    ws.dial2.cur_q = cur;
                    while si < ws.seed_buf.len() && ws.seed_buf[si].0 <= cur {
                        if !ws.dial2.try_push(ws.seed_buf[si].1, ws.seed_buf[si].0) {
                            overflow = true;
                            stopped_in_ring = true;
                            break;
                        }
                        si += 1;
                    }
                }
                if stopped_in_ring || overflow {
                    ws.dial2.cleanup();
                }
                if overflow {
                    return Err(BpathError::Truncated);
                }
            }
        }
        Executor::Radix16 => {
            let init_ord = enc::<SIGNED>(canon_zero(cfg.min_seed_d));
            ws.radix16.clear(init_ord);
            let mut i = 0usize;
            while i < seeds.len() {
                let s = seeds[i];
                let d0 = canon_zero(match seed_d {
                    Some(sd) => sd[i],
                    None => 0.0,
                });
                if d0.is_finite()
                    && (FAST || in_budget(d0, opts.budget, cfg.bounded, cfg.exclusive))
                {
                    state.init_seed(s as usize, s, d0);
                    ws.radix16.push(enc::<SIGNED>(d0), s);
                }
                i += 1;
            }
            while let Some((k, u)) = ws
                .radix16
                .pop_live::<K>(|v| state.cur_key::<SIGNED>(v as usize))
            {
                let ui = u as usize;
                let du = dec::<SIGNED>(k);
                if !FAST && !in_budget(du, opts.budget, cfg.bounded, cfg.exclusive) {
                    break;
                }
                state.on_settle(u, du);
                settled += 1;
                last_settled = du;
                if !FAST {
                    if has_t && ws.tgt.stamp[ui] == cfg.tgt_gen {
                        ws.tgt.stamp[ui] = 0;
                        rem_t -= 1;
                        if stop_any || rem_t == 0 {
                            early = true;
                            break;
                        }
                    }
                    if opts.max_settled > 0 && settled >= opts.max_settled {
                        early = true;
                        break;
                    }
                }
                let u_root = state.root_of(ui);
                let r16 = &mut ws.radix16;
                relax_edges::<S, FAST, K>(
                    state,
                    g,
                    u,
                    ui,
                    du,
                    u_root,
                    opts.budget,
                    cfg.bounded,
                    cfg.exclusive,
                    |nd, v| r16.push(enc::<SIGNED>(nd), v),
                );
            }
        }
        Executor::Radix2 => {
            let init_ord = enc::<SIGNED>(canon_zero(cfg.min_seed_d));
            ws.radix2.clear(init_ord);
            let mut i = 0usize;
            while i < seeds.len() {
                let s = seeds[i];
                let d0 = canon_zero(match seed_d {
                    Some(sd) => sd[i],
                    None => 0.0,
                });
                if d0.is_finite()
                    && (FAST || in_budget(d0, opts.budget, cfg.bounded, cfg.exclusive))
                {
                    state.init_seed(s as usize, s, d0);
                    ws.radix2.push(enc::<SIGNED>(d0), s);
                }
                i += 1;
            }
            while let Some((k, u)) = ws
                .radix2
                .pop_live::<K>(|v| state.cur_key::<SIGNED>(v as usize))
            {
                let ui = u as usize;
                let du = dec::<SIGNED>(k);
                if !FAST && !in_budget(du, opts.budget, cfg.bounded, cfg.exclusive) {
                    break;
                }
                state.on_settle(u, du);
                settled += 1;
                last_settled = du;
                if !FAST {
                    if has_t && ws.tgt.stamp[ui] == cfg.tgt_gen {
                        ws.tgt.stamp[ui] = 0;
                        rem_t -= 1;
                        if stop_any || rem_t == 0 {
                            early = true;
                            break;
                        }
                    }
                    if opts.max_settled > 0 && settled >= opts.max_settled {
                        early = true;
                        break;
                    }
                }
                let u_root = state.root_of(ui);
                let r2 = &mut ws.radix2;
                relax_edges::<S, FAST, K>(
                    state,
                    g,
                    u,
                    ui,
                    du,
                    u_root,
                    opts.budget,
                    cfg.bounded,
                    cfg.exclusive,
                    |nd, v| r2.push(enc::<SIGNED>(nd), v),
                );
            }
        }
        Executor::Auto => unreachable!(),
    }

    Ok(mk_res(
        settled,
        if early { last_settled } else { opts.budget },
        cfg.exec,
        early,
    ))
}

fn dispatch_general_k<S: State, const K: u8>(
    ws: &mut Workspace,
    state: &mut S,
    g: &CsrGraph,
    seeds: &[u32],
    seed_d: Option<&[f64]>,
    opts: &Options<'_>,
    cfg: &Cfg,
) -> Result<SolveResult, BpathError> {
    let fast = !cfg.bounded && cfg.remaining_targets == 0 && opts.max_settled == 0;
    match (cfg.any_neg_seed, fast) {
        (false, true) => run_general::<S, false, true, K>(ws, state, g, seeds, seed_d, opts, cfg),
        (false, false) => run_general::<S, false, false, K>(ws, state, g, seeds, seed_d, opts, cfg),
        (true, true) => run_general::<S, true, true, K>(ws, state, g, seeds, seed_d, opts, cfg),
        (true, false) => run_general::<S, true, false, K>(ws, state, g, seeds, seed_d, opts, cfg),
    }
}

fn dispatch_general<S: State>(
    ws: &mut Workspace,
    state: &mut S,
    g: &CsrGraph,
    seeds: &[u32],
    seed_d: Option<&[f64]>,
    opts: &Options<'_>,
    cfg: &Cfg,
) -> Result<SolveResult, BpathError> {
    match cfg.kernel_id {
        K_SCALAR => dispatch_general_k::<S, K_SCALAR>(ws, state, g, seeds, seed_d, opts, cfg),
        K_SWAR => dispatch_general_k::<S, K_SWAR>(ws, state, g, seeds, seed_d, opts, cfg),
        K_SWAR_PIPE => dispatch_general_k::<S, K_SWAR_PIPE>(ws, state, g, seeds, seed_d, opts, cfg),
        _ => dispatch_general_k::<S, K_SIMD128>(ws, state, g, seeds, seed_d, opts, cfg),
    }
}

fn dispatch_u32_k<const K: u8>(
    ws: &mut Workspace,
    g: &CsrGraph,
    seeds: &[u32],
    seed_d: Option<&[f64]>,
    cfg: &Cfg,
    d_out: &mut [f64],
    pr_out: Option<&mut [u32]>,
    root_out: Option<&mut [u32]>,
) -> SolveResult {
    match (pr_out.is_some(), root_out.is_some()) {
        (false, false) => run_dial_u32_dense::<K, false, false>(ws, g, seeds, seed_d, cfg, d_out, None, None),
        (true, false) => run_dial_u32_dense::<K, true, false>(ws, g, seeds, seed_d, cfg, d_out, pr_out, None),
        (false, true) => run_dial_u32_dense::<K, false, true>(ws, g, seeds, seed_d, cfg, d_out, None, root_out),
        (true, true) => run_dial_u32_dense::<K, true, true>(ws, g, seeds, seed_d, cfg, d_out, pr_out, root_out),
    }
}

pub fn solve(
    ws: &mut Workspace,
    g: &CsrGraph,
    seeds: &[u32],
    seed_d: Option<&[f64]>,
    opts: &Options<'_>,
    d_out: &mut [f64],
    mut pr_out: Option<&mut [u32]>,
    mut root_out: Option<&mut [u32]>,
) -> Result<SolveResult, BpathError> {
    let n = g.num_nodes() as usize;
    if d_out.len() < n {
        return Err(BpathError::VertexOutOfBounds);
    }
    if let Some(ref p) = pr_out {
        if p.len() < n {
            return Err(BpathError::VertexOutOfBounds);
        }
    }
    if let Some(ref r) = root_out {
        if r.len() < n {
            return Err(BpathError::VertexOutOfBounds);
        }
    }

    let cfg = validate_and_select(ws, g, seeds, seed_d, opts, false)?;

    let use_u32_dial = cfg.exec == Executor::Dial2
        && cfg.dial_exact_u32
        && cfg.kernel_id != K_SCALAR
        && !cfg.bounded
        && cfg.remaining_targets == 0
        && opts.max_settled == 0;

    if !cfg.min_seed_d.is_finite() {
        d_out[..n].fill(f64::INFINITY);
        if let Some(ref mut pr) = pr_out {
            pr[..n].fill(NO_NODE);
        }
        if let Some(ref mut rt) = root_out {
            rt[..n].fill(NO_NODE);
        }
        return Ok(mk_res(0, opts.budget, cfg.exec, false));
    }

    if use_u32_dial {
        let res = match cfg.kernel_id {
            K_SWAR => dispatch_u32_k::<K_SWAR>(ws, g, seeds, seed_d, &cfg, d_out, pr_out, root_out),
            K_SWAR_PIPE => {
                dispatch_u32_k::<K_SWAR_PIPE>(ws, g, seeds, seed_d, &cfg, d_out, pr_out, root_out)
            }
            _ => dispatch_u32_k::<K_SIMD128>(ws, g, seeds, seed_d, &cfg, d_out, pr_out, root_out),
        };
        return Ok(res);
    }

    d_out[..n].fill(f64::INFINITY);
    if let Some(ref mut pr) = pr_out {
        pr[..n].fill(NO_NODE);
    }
    if let Some(ref mut rt) = root_out {
        rt[..n].fill(NO_NODE);
    }
    match (pr_out.is_some(), root_out.is_some()) {
        (false, false) => {
            let mut state = DenseState::<false, false> {
                d: d_out,
                pr: None,
                rt: None,
            };
            dispatch_general(ws, &mut state, g, seeds, seed_d, opts, &cfg)
        }
        (true, false) => {
            let mut state = DenseState::<true, false> {
                d: d_out,
                pr: pr_out,
                rt: None,
            };
            dispatch_general(ws, &mut state, g, seeds, seed_d, opts, &cfg)
        }
        (false, true) => {
            let mut state = DenseState::<false, true> {
                d: d_out,
                pr: None,
                rt: root_out,
            };
            dispatch_general(ws, &mut state, g, seeds, seed_d, opts, &cfg)
        }
        (true, true) => {
            let mut state = DenseState::<true, true> {
                d: d_out,
                pr: pr_out,
                rt: root_out,
            };
            dispatch_general(ws, &mut state, g, seeds, seed_d, opts, &cfg)
        }
    }
}

fn query_sparse_inner(
    ws: &mut Workspace,
    g: &CsrGraph,
    seeds: &[u32],
    seed_d: Option<&[f64]>,
    opts: &Options<'_>,
    out: Option<&mut Vec<SettledEntry>>,
) -> Result<SolveResult, BpathError> {
    let cfg = validate_and_select(ws, g, seeds, seed_d, opts, true)?;
    if !cfg.min_seed_d.is_finite() {
        return Ok(mk_res(0, opts.budget, cfg.exec, false));
    }
    let gen = ws.sp.next_gen(g.num_nodes() as usize);
    let mut sp = core::mem::take(&mut ws.sp);
    let mut state = SparseState {
        sp: &mut sp,
        gen,
        out,
    };
    let res = dispatch_general(ws, &mut state, g, seeds, seed_d, opts, &cfg);
    ws.sp = sp;
    res
}

pub fn query_sparse(
    ws: &mut Workspace,
    g: &CsrGraph,
    seeds: &[u32],
    seed_d: Option<&[f64]>,
    opts: &Options<'_>,
    out: &mut Vec<SettledEntry>,
) -> Result<SolveResult, BpathError> {
    out.clear();
    query_sparse_inner(ws, g, seeds, seed_d, opts, Some(out))
}

pub fn sssp(
    ws: &mut Workspace,
    g: &CsrGraph,
    src: u32,
    d_out: &mut [f64],
    pr_out: Option<&mut [u32]>,
) -> Result<SolveResult, BpathError> {
    solve(
        ws,
        g,
        &[src],
        None,
        &Options::default(),
        d_out,
        pr_out,
        None,
    )
}

pub fn driving_distance(
    ws: &mut Workspace,
    g: &CsrGraph,
    seeds: &[u32],
    budget: f64,
    out: &mut Vec<SettledEntry>,
) -> Result<SolveResult, BpathError> {
    query_sparse(
        ws,
        g,
        seeds,
        None,
        &Options {
            budget,
            bound_mode: BoundMode::Inclusive,
            ..Options::default()
        },
        out,
    )
}

pub fn shortest_path(
    ws: &mut Workspace,
    g: &CsrGraph,
    start: u32,
    goal: u32,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    let n = g.num_nodes();
    if start >= n {
        return Err(BpathError::BadSource(start));
    }
    if goal >= n {
        return Err(BpathError::BadTarget(goal));
    }
    if start == goal {
        return Ok(Some((0.0, vec![start])));
    }
    let nu = n as usize;
    if g.all_int
        && g.dial_ring_ok
        && g.dial_scale == 1
        && !g.nbr_vw.is_empty()
        && (nu as u64).saturating_mul(g.max_w as u64) < (u32::MAX as u64)
    {
        return Ok(shortest_path_dial_u32(ws, g, start, goal));
    }
    let targets = [goal];
    query_sparse_inner(
        ws,
        g,
        &[start],
        None,
        &Options {
            targets: &targets,
            target_stop: TargetStop::Any,
            ..Options::default()
        },
        None,
    )?;
    let total = match ws.sparse_node(goal) {
        Some((t, _, _)) => t,
        None => return Ok(None),
    };
    let mut path = Vec::new();
    let mut cur = goal;
    while let Some((_, pr, _)) = ws.sparse_node(cur) {
        path.push(cur);
        if cur == start || pr == NO_NODE {
            break;
        }
        cur = pr;
    }
    path.as_mut_slice().reverse();
    Ok(Some((total, path)))
}

fn shortest_path_dial_u32(
    ws: &mut Workspace,
    g: &CsrGraph,
    start: u32,
    goal: u32,
) -> Option<(f64, Vec<u32>)> {
    let nu = g.num_nodes() as usize;
    ws.ensure_capacity(nu);
    let b_gen = ws.bi_sp.next_gen(nu);
    ws.dial2.prepare(g.dial_ring_size, 4096);

    let si = start as usize;
    ws.bi_sp.stamp[si] = b_gen;
    ws.bi_sp.root[si] = 0;
    ws.bi_sp.pr[si] = NO_NODE;
    ws.dial2.cur_q = 0;
    ws.dial2.push_unchecked(start, 0);

    let mask = ws.dial2.ring_mask();
    let mut cur_q = 0u64;
    let mut found_d: Option<u32> = None;
    let offsets = g.offset.as_slice();
    let nbr_vw = g.nbr_vw.as_slice();

    let mut done = false;
    while !done {
        let slot = (cur_q as usize) & mask;
        let du = cur_q as u32;
        while let Some(u) = ws.dial2.pop_slot(slot) {
            let ui = u as usize;
            unsafe {
                if *ws.bi_sp.root.as_slice().get_unchecked(ui) != du {
                    continue;
                }
                if u == goal {
                    found_d = Some(du);
                    done = true;
                    break;
                }
                let mut ei = *offsets.get_unchecked(ui) as usize;
                let e_end = *offsets.get_unchecked(ui + 1) as usize;
                while ei < e_end {
                    let vw = *nbr_vw.get_unchecked(ei);
                    let v = vw as u32;
                    let nd = du + (vw >> 32) as u32;
                    let vi = v as usize;
                    if *ws.bi_sp.stamp.as_slice().get_unchecked(vi) != b_gen
                        || nd < *ws.bi_sp.root.as_slice().get_unchecked(vi)
                    {
                        *ws.bi_sp.stamp.as_mut_slice().get_unchecked_mut(vi) = b_gen;
                        *ws.bi_sp.root.as_mut_slice().get_unchecked_mut(vi) = nd;
                        *ws.bi_sp.pr.as_mut_slice().get_unchecked_mut(vi) = u;
                        ws.dial2.push_unchecked(v, nd as u64);
                    }
                    ei += 1;
                }
            }
        }
        if done {
            break;
        }
        ws.dial2.clear_slot_occ(slot);
        match ws.dial2.next_occupied_q::<K_SIMD128>(slot) {
            Some(nq) => {
                cur_q = nq;
                ws.dial2.cur_q = nq;
            }
            None => break,
        }
    }

    ws.dial2.cleanup();
    let total = match found_d {
        Some(t) => t,
        None => return None,
    };
    let mut path = Vec::new();
    let mut cur = goal;
    loop {
        path.push(cur);
        if cur == start {
            break;
        }
        cur = ws.bi_sp.pr[cur as usize];
        if cur == NO_NODE {
            break;
        }
    }
    path.as_mut_slice().reverse();
    Some((total as f64, path))
}

pub fn voronoi(
    ws: &mut Workspace,
    g: &CsrGraph,
    seeds: &[u32],
    max_cost: f64,
    out: &mut Vec<SettledEntry>,
) -> Result<SolveResult, BpathError> {
    driving_distance(ws, g, seeds, max_cost, out)
}
