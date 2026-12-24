use crate::queue::{dial_ring_size_for, DIAL_MIN_RING, DIAL_RING_CAP, DIAL_SCALE_DEFAULT};
use crate::BpathError;
use alloc::vec;
use alloc::vec::Vec;

/// Pure-`core` exact integer check for IEEE-754 doubles.
#[inline(always)]
pub(crate) fn is_exact_int(x: f64) -> bool {
    let a = f64::from_bits(x.to_bits() & 0x7FFF_FFFF_FFFF_FFFF);
    x.is_finite() && (a >= 4_503_599_627_370_496.0 || ((a as u64) as f64 == a))
}

/// Sentinel predecessor / root value indicating "no predecessor" (seed vertex).
pub const NO_NODE: u32 = u32::MAX;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Edge {
    pub w: f64,
    pub v: u32,
}

#[derive(Debug, Clone)]
pub struct CsrGraph {
    pub(crate) n: u32,
    pub(crate) offset: Vec<u32>,
    pub(crate) edges: Vec<Edge>,
    /// Compact 8-byte SWAR packed `(w_u32 << 32) | v_u32` arcs for exact integer graphs.
    pub(crate) nbr_vw: Vec<u64>,
    pub(crate) max_w: f64,
    pub(crate) min_pos_w: f64,
    pub(crate) mean_weight: f64,
    pub(crate) all_int: bool,
    pub(crate) dial_ring_ok: bool,
    pub(crate) dial_scale: u64,
    pub(crate) dial_ring_size: usize,
}

impl CsrGraph {
    fn build_validated(n: u32, offset: Vec<u32>, edges: Vec<Edge>) -> Result<Self, BpathError> {
        let mut max_w = 0.0_f64;
        let mut min_pos_w = f64::INFINITY;
        let mut sum_w = 0.0_f64;
        let mut all_int = true;
        let mut idx = 0usize;
        while idx < edges.len() {
            let e = edges[idx];
            if e.v >= n {
                return Err(BpathError::VertexOutOfBounds);
            }
            if !e.w.is_finite() || e.w < 0.0 {
                return Err(BpathError::InvalidWeight);
            }
            if e.w > max_w {
                max_w = e.w;
            }
            if e.w > 0.0 && e.w < min_pos_w {
                min_pos_w = e.w;
            }
            if all_int && !is_exact_int(e.w) {
                all_int = false;
            }
            sum_w += e.w;
            idx += 1;
        }

        let mut nbr_vw = Vec::new();
        if all_int && max_w <= u32::MAX as f64 {
            nbr_vw = Vec::with_capacity(edges.len());
            let mut j = 0usize;
            while j < edges.len() {
                let e = edges[j];
                nbr_vw.push(((e.w as u32 as u64) << 32) | (e.v as u64));
                j += 1;
            }
        }

        let mean_weight = if edges.is_empty() {
            0.0
        } else {
            sum_w / edges.len() as f64
        };

        // Precompute Dial2 ring geometry & quantization scale (matching bpath 0.2.1).
        let mut scale: u64;
        let mut r: Option<usize>;
        if all_int {
            scale = 1u64;
            r = dial_ring_size_for(max_w, 1);
        } else {
            scale = DIAL_SCALE_DEFAULT;
            r = dial_ring_size_for(max_w, scale);
            if let Some(r0) = r {
                let mut rn = DIAL_MIN_RING;
                let target_n = (n as usize).saturating_add(1);
                while rn < target_n && rn < DIAL_RING_CAP {
                    rn <<= 1;
                }
                if rn < r0 {
                    let s = if max_w > 0.0 {
                        let cap = (rn as f64 - 2.0) / max_w;
                        if cap > 1.0 {
                            cap as u64
                        } else {
                            1
                        }
                    } else {
                        1
                    };
                    if s < scale {
                        scale = s;
                        r = dial_ring_size_for(max_w, scale);
                    }
                }
            }
            while r.is_none() && scale > 1 {
                scale >>= 1;
                r = dial_ring_size_for(max_w, scale);
            }
        }

        let (dial_ring_ok, dial_scale, dial_ring_size) = match r {
            Some(rs) => {
                if max_w > 0.0 && max_w * (scale as f64) < 1.0 {
                    (false, 1, 0)
                } else {
                    (true, scale, rs)
                }
            }
            None => (false, 1, 0),
        };

        Ok(Self {
            n,
            offset,
            edges,
            nbr_vw,
            max_w,
            min_pos_w,
            mean_weight,
            all_int,
            dial_ring_ok,
            dial_scale,
            dial_ring_size,
        })
    }

    pub fn from_directed_vec(n: u32, raw: &[(u32, u32, f64)]) -> Result<Self, BpathError> {
        if n == u32::MAX {
            return Err(BpathError::VertexOutOfBounds);
        }
        let nu = n as usize;
        let mut deg = vec![0u32; nu];
        let mut i = 0usize;
        while i < raw.len() {
            let (u, v, w) = raw[i];
            if u >= n || v >= n {
                return Err(BpathError::VertexOutOfBounds);
            }
            if !w.is_finite() || w < 0.0 {
                return Err(BpathError::InvalidWeight);
            }
            let ui = u as usize;
            let next_deg = deg[ui].checked_add(1).ok_or(BpathError::VertexOutOfBounds)?;
            deg[ui] = next_deg;
            i += 1;
        }
        if raw.len() >= u32::MAX as usize {
            return Err(BpathError::VertexOutOfBounds);
        }
        let mut offset = Vec::with_capacity(nu + 1);
        offset.push(0);
        let mut acc = 0u32;
        let mut u = 0usize;
        while u < nu {
            acc = acc.checked_add(deg[u]).ok_or(BpathError::VertexOutOfBounds)?;
            offset.push(acc);
            u += 1;
        }
        let mut edges = vec![Edge { w: 0.0, v: 0 }; raw.len()];
        let mut cursor = Vec::with_capacity(nu);
        let mut k = 0usize;
        while k < nu {
            cursor.push(offset[k]);
            k += 1;
        }
        let mut j = 0usize;
        while j < raw.len() {
            let (src, dst, w) = raw[j];
            let si = src as usize;
            let pos = cursor[si] as usize;
            cursor[si] += 1;
            edges[pos] = Edge { w, v: dst };
            j += 1;
        }
        Self::build_validated(n, offset, edges)
    }

    pub fn from_raw_csr(n: u32, offset: Vec<u32>, edges: Vec<Edge>) -> Result<Self, BpathError> {
        if n == u32::MAX
            || offset.len() != n as usize + 1
            || offset[0] != 0
            || offset[n as usize] as usize != edges.len()
        {
            return Err(BpathError::VertexOutOfBounds);
        }
        let mut i = 0usize;
        while i + 1 < offset.len() {
            if offset[i] > offset[i + 1] {
                return Err(BpathError::VertexOutOfBounds);
            }
            i += 1;
        }
        Self::build_validated(n, offset, edges)
    }

    #[inline]
    pub fn num_nodes(&self) -> u32 {
        self.n
    }

    #[inline]
    pub fn num_arcs(&self) -> usize {
        self.edges.len()
    }

    #[inline]
    pub fn neighbors(&self, u: u32) -> &[Edge] {
        let ui = u as usize;
        let start = self.offset[ui] as usize;
        let end = self.offset[ui + 1] as usize;
        &self.edges[start..end]
    }

    #[inline]
    pub fn arc_range(&self, u: u32) -> (usize, usize) {
        let ui = u as usize;
        (self.offset[ui] as usize, self.offset[ui + 1] as usize)
    }

    #[inline]
    pub fn offsets(&self) -> &[u32] {
        &self.offset
    }

    #[inline]
    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }

    #[inline]
    pub fn max_weight(&self) -> f64 {
        self.max_w
    }

    #[inline]
    pub fn min_positive_weight(&self) -> f64 {
        self.min_pos_w
    }

    #[inline]
    pub fn mean_weight(&self) -> f64 {
        self.mean_weight
    }

    #[inline]
    pub fn all_integer_weights(&self) -> bool {
        self.all_int
    }
}
