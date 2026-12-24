//! Benchmark driver matching all 10 workloads (+ 50-hop P2P) from
//! `bpath-0.2.1/benches/vs_petgraph.rs` with identical `splitmix64` seeds.
//!
//! Intended to be compiled with Rattle's self-hosted `-O3` compiler
//! (`o3 = True, whole_program = True`) on a machine with >= 32 GiB RAM,
//! and run pinned to one physical core (`taskset -c 2`).

use bpath::{
    driving_distance, f64_total_cmp, query_sparse, shortest_path, solve, CsrGraph, Executor,
    Kernel, Options, SettledEntry, Workspace,
};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::time::Instant;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[derive(Copy, Clone, PartialEq)]
struct HeapItem {
    d: f64,
    v: u32,
}

impl Eq for HeapItem {}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        match f64_total_cmp(other.d, self.d) {
            Ordering::Equal => {
                if self.v < other.v {
                    Ordering::Less
                } else if self.v > other.v {
                    Ordering::Greater
                } else {
                    Ordering::Equal
                }
            }
            ord => ord,
        }
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn std_binary_heap_sssp(g: &CsrGraph, src: u32, d_out: &mut [f64]) {
    d_out.fill(f64::INFINITY);
    d_out[src as usize] = 0.0;
    let mut pq: BinaryHeap<HeapItem> = BinaryHeap::new();
    pq.push(HeapItem { d: 0.0, v: src });
    while let Some(item) = pq.pop() {
        let d = item.d;
        let v = item.v;
        if d > d_out[v as usize] {
            continue;
        }
        let nbrs = g.neighbors(v);
        let mut i = 0usize;
        while i < nbrs.len() {
            let e = nbrs[i];
            let nd = d + e.w;
            if nd < d_out[e.v as usize] {
                d_out[e.v as usize] = nd;
                pq.push(HeapItem { d: nd, v: e.v });
            }
            i += 1;
        }
    }
}

#[derive(Clone, Copy)]
enum WeightRegime {
    Int100,
    UniformFloat100,
    WideFloat1e6,
}

fn build_grid(w: u32, h: u32, regime: WeightRegime) -> CsrGraph {
    let n = w * h;
    let mut arcs: Vec<(u32, u32, f64)> = Vec::with_capacity((n as usize) * 4);
    let mut rng: u64 = match regime {
        WeightRegime::Int100 => 0x1234_5678,
        WeightRegime::UniformFloat100 => 0x8765_4321,
        WeightRegime::WideFloat1e6 => 0xCAFE_BABE,
    };

    let mut y = 0u32;
    while y < h {
        let mut x = 0u32;
        while x < w {
            let u = y * w + x;
            if x + 1 < w {
                let r = splitmix64(&mut rng);
                let weight = match regime {
                    WeightRegime::Int100 => ((r % 100) + 1) as f64,
                    WeightRegime::UniformFloat100 => {
                        ((r >> 11) as f64) * (100.0 / 9_007_199_254_740_992.0)
                    }
                    WeightRegime::WideFloat1e6 => {
                        let exp = ((r & 0xFFFF) as f64 / 65535.0) * 6.0 - 2.0;
                        10.0_f64.powf(exp)
                    }
                };
                arcs.push((u, u + 1, weight));
                arcs.push((u + 1, u, weight));
            }
            if y + 1 < h {
                let r = splitmix64(&mut rng);
                let weight = match regime {
                    WeightRegime::Int100 => ((r % 100) + 1) as f64,
                    WeightRegime::UniformFloat100 => {
                        ((r >> 11) as f64) * (100.0 / 9_007_199_254_740_992.0)
                    }
                    WeightRegime::WideFloat1e6 => {
                        let exp = ((r & 0xFFFF) as f64 / 65535.0) * 6.0 - 2.0;
                        10.0_f64.powf(exp)
                    }
                };
                arcs.push((u, u + w, weight));
                arcs.push((u + w, u, weight));
            }
            x += 1;
        }
        y += 1;
    }
    CsrGraph::from_directed_vec(n, &arcs).unwrap()
}

fn build_random_m5n(n: u32, m: usize, regime: WeightRegime) -> CsrGraph {
    let mut arcs: Vec<(u32, u32, f64)> = Vec::with_capacity(m);
    let mut rng: u64 = match regime {
        WeightRegime::Int100 => 0x55AA_1234,
        _ => 0x99BB_4321,
    };
    let mut i = 0usize;
    while i < m {
        let u = (splitmix64(&mut rng) % n as u64) as u32;
        let v = (splitmix64(&mut rng) % n as u64) as u32;
        let r = splitmix64(&mut rng);
        let weight = match regime {
            WeightRegime::Int100 => ((r % 100) + 1) as f64,
            _ => ((r >> 11) as f64) * (100.0 / 9_007_199_254_740_992.0),
        };
        arcs.push((u, v, weight));
        i += 1;
    }
    CsrGraph::from_directed_vec(n, &arcs).unwrap()
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.as_mut_slice().sort_unstable_by(|a, b| f64_total_cmp(*a, *b));
    xs[xs.len() / 2]
}

fn f64_abs(x: f64) -> f64 {
    if x < 0.0 { -x } else { x }
}

fn f64_min(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

fn time_kernel(
    ws: &mut Workspace,
    csr: &CsrGraph,
    src: u32,
    kernel: Kernel,
    executor: Executor,
    d_out: &mut [f64],
    reps: usize,
) -> f64 {
    let opts = Options {
        executor,
        kernel,
        ..Options::default()
    };
    let mut samples: Vec<f64> = Vec::with_capacity(reps);
    let mut r = 0usize;
    while r < reps {
        let t0 = Instant::now();
        solve(ws, csr, &[src], None, &opts, d_out, None, None).unwrap();
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        r += 1;
    }
    median(samples)
}

fn check_exact(d_bp: &[f64], d_bh: &[f64], label: &str) {
    let mut i = 0usize;
    while i < d_bh.len() {
        if d_bh[i].is_infinite() {
            if !d_bp[i].is_infinite() {
                panic!("mismatch (inf) in {} at {}", label, i);
            }
        } else if f64_abs(d_bp[i] - d_bh[i]) >= 1e-9 {
            panic!("mismatch in {} at {}: {} vs {}", label, i, d_bp[i], d_bh[i]);
        }
        i += 1;
    }
}

fn bench_grid_workload(name: &str, w: u32, h: u32, regime: WeightRegime, reps: usize) {
    let csr = build_grid(w, h, regime);
    let n = csr.num_nodes();
    let src = (h / 2) * w + (w / 2);

    let mut ws = Workspace::with_capacity(n as usize);
    let mut d_bp = vec![f64::INFINITY; n as usize];
    let mut d_bh = vec![f64::INFINITY; n as usize];

    std_binary_heap_sssp(&csr, src, &mut d_bh);
    let kernels = [Kernel::Scalar, Kernel::Swar, Kernel::SwarPipe, Kernel::Simd128];
    let mut ki = 0usize;
    while ki < kernels.len() {
        let k = kernels[ki];
        solve(
            &mut ws,
            &csr,
            &[src],
            None,
            &Options {
                kernel: k,
                ..Options::default()
            },
            &mut d_bp,
            None,
            None,
        )
        .unwrap();
        check_exact(&d_bp, &d_bh, name);
        ki += 1;
    }

    let exec_used = solve(
        &mut ws,
        &csr,
        &[src],
        None,
        &Options::default(),
        &mut d_bp,
        None,
        None,
    )
    .unwrap()
    .executor_used;

    let m_scalar = time_kernel(&mut ws, &csr, src, Kernel::Scalar, Executor::Auto, &mut d_bp, reps);
    let m_swar = time_kernel(&mut ws, &csr, src, Kernel::Swar, Executor::Auto, &mut d_bp, reps);
    let m_pipe = time_kernel(&mut ws, &csr, src, Kernel::SwarPipe, Executor::Auto, &mut d_bp, reps);
    let m_simd128 = time_kernel(&mut ws, &csr, src, Kernel::Simd128, Executor::Auto, &mut d_bp, reps);
    let m_r16 = time_kernel(&mut ws, &csr, src, Kernel::Auto, Executor::Radix16, &mut d_bp, reps);

    let mut t_bh: Vec<f64> = Vec::with_capacity(reps);
    let mut r = 0usize;
    while r < reps {
        let t0 = Instant::now();
        std_binary_heap_sssp(&csr, src, &mut d_bh);
        t_bh.push(t0.elapsed().as_secs_f64() * 1000.0);
        r += 1;
    }
    let m_bh = median(t_bh);
    let m_best = f64_min(f64_min(m_scalar, m_swar), f64_min(m_pipe, m_simd128));

    let budget = match regime {
        WeightRegime::WideFloat1e6 => 15.0,
        _ => 900.0,
    };
    let mut settled: Vec<SettledEntry> = Vec::new();
    driving_distance(&mut ws, &csr, &[src], budget, &mut settled).unwrap();
    let iso_cnt = settled.len();

    let mut t_iso: Vec<f64> = Vec::with_capacity(reps * 3);
    let mut ir = 0usize;
    while ir < reps * 3 {
        let t0 = Instant::now();
        query_sparse(
            &mut ws,
            &csr,
            &[src],
            None,
            &Options {
                budget,
                ..Options::default()
            },
            &mut settled,
        )
        .unwrap();
        t_iso.push(t0.elapsed().as_secs_f64() * 1000.0);
        ir += 1;
    }
    let m_iso = median(t_iso);

    println!(
        "{} | n={} | exec={} | scalar={:.2} | swar={:.2} | pipe={:.2} | simd128={:.2} | r16={:.2} | BHeap={:.2} ({:.2}x) | iso({})={:.3} ms",
        name,
        n,
        exec_used.as_str(),
        m_scalar,
        m_swar,
        m_pipe,
        m_simd128,
        m_r16,
        m_bh,
        m_bh / m_best,
        iso_cnt,
        m_iso,
    );

    if n == 500_000 {
        if let WeightRegime::Int100 = regime {
            let goal = (h / 2 + 25) * w + (w / 2 + 25);
            let mut t_p2p: Vec<f64> = Vec::with_capacity(reps * 3);
            let mut p2p_dist = 0.0;
            let mut pr = 0usize;
            while pr < reps * 3 {
                let t0 = Instant::now();
                p2p_dist = shortest_path(&mut ws, &csr, src, goal).unwrap().unwrap().0;
                t_p2p.push(t0.elapsed().as_secs_f64() * 1000.0);
                pr += 1;
            }
            if f64_abs(p2p_dist - d_bh[goal as usize]) >= 1e-9 {
                panic!("P2P mismatch: {} vs {}", p2p_dist, d_bh[goal as usize]);
            }
            let m_p2p = median(t_p2p);
            println!("  -> P2P shortest_path (500K int, 50-hop) | bpath-rattle={:.3} ms", m_p2p);
        }
    }
}

fn bench_random_workload(
    name: &str,
    n: u32,
    m: usize,
    regime: WeightRegime,
    iso_budget: f64,
    reps: usize,
) {
    let csr = build_random_m5n(n, m, regime);
    let src = 0u32;
    let mut ws = Workspace::with_capacity(n as usize);
    let mut d_bp = vec![f64::INFINITY; n as usize];
    let mut d_bh = vec![f64::INFINITY; n as usize];

    std_binary_heap_sssp(&csr, src, &mut d_bh);
    let kernels = [Kernel::Scalar, Kernel::Swar, Kernel::SwarPipe, Kernel::Simd128];
    let mut ki = 0usize;
    while ki < kernels.len() {
        let k = kernels[ki];
        solve(
            &mut ws,
            &csr,
            &[src],
            None,
            &Options {
                kernel: k,
                ..Options::default()
            },
            &mut d_bp,
            None,
            None,
        )
        .unwrap();
        check_exact(&d_bp, &d_bh, name);
        ki += 1;
    }

    let exec_used = solve(
        &mut ws,
        &csr,
        &[src],
        None,
        &Options::default(),
        &mut d_bp,
        None,
        None,
    )
    .unwrap()
    .executor_used;

    let m_scalar = time_kernel(&mut ws, &csr, src, Kernel::Scalar, Executor::Auto, &mut d_bp, reps);
    let m_swar = time_kernel(&mut ws, &csr, src, Kernel::Swar, Executor::Auto, &mut d_bp, reps);
    let m_pipe = time_kernel(&mut ws, &csr, src, Kernel::SwarPipe, Executor::Auto, &mut d_bp, reps);
    let m_simd128 = time_kernel(&mut ws, &csr, src, Kernel::Simd128, Executor::Auto, &mut d_bp, reps);
    let m_r16 = time_kernel(&mut ws, &csr, src, Kernel::Auto, Executor::Radix16, &mut d_bp, reps);

    let mut t_bh: Vec<f64> = Vec::with_capacity(reps);
    let mut r = 0usize;
    while r < reps {
        let t0 = Instant::now();
        std_binary_heap_sssp(&csr, src, &mut d_bh);
        t_bh.push(t0.elapsed().as_secs_f64() * 1000.0);
        r += 1;
    }
    let m_bh = median(t_bh);
    let m_best = f64_min(f64_min(m_scalar, m_swar), f64_min(m_pipe, m_simd128));

    let mut settled: Vec<SettledEntry> = Vec::new();
    driving_distance(&mut ws, &csr, &[src], iso_budget, &mut settled).unwrap();
    let iso_cnt = settled.len();
    let mut t_iso: Vec<f64> = Vec::with_capacity(reps * 3);
    let mut ir = 0usize;
    while ir < reps * 3 {
        let t0 = Instant::now();
        query_sparse(
            &mut ws,
            &csr,
            &[src],
            None,
            &Options {
                budget: iso_budget,
                ..Options::default()
            },
            &mut settled,
        )
        .unwrap();
        t_iso.push(t0.elapsed().as_secs_f64() * 1000.0);
        ir += 1;
    }
    let m_iso = median(t_iso);

    println!(
        "{} | n={} | exec={} | scalar={:.2} | swar={:.2} | pipe={:.2} | simd128={:.2} | r16={:.2} | BHeap={:.2} ({:.2}x) | iso({})={:.3} ms",
        name,
        n,
        exec_used.as_str(),
        m_scalar,
        m_swar,
        m_pipe,
        m_simd128,
        m_r16,
        m_bh,
        m_bh / m_best,
        iso_cnt,
        m_iso,
    );
}

fn main() {
    let mut quick = false;
    for arg in std::env::args() {
        if arg == "--quick" {
            quick = true;
        }
    }

    println!("=== bpath-rattle (-O3 portable core::simd) vs std::collections::BinaryHeap ===");
    if quick {
        bench_grid_workload("Road Grid 10K (int [1..100])", 100, 100, WeightRegime::Int100, 5);
        bench_grid_workload(
            "Road Grid 10K (unif [0,100))",
            100,
            100,
            WeightRegime::UniformFloat100,
            5,
        );
        return;
    }

    bench_grid_workload("Road Grid 250K (int [1..100])", 500, 500, WeightRegime::Int100, 7);
    bench_grid_workload(
        "Road Grid 250K (unif [0,100))",
        500,
        500,
        WeightRegime::UniformFloat100,
        7,
    );
    bench_grid_workload(
        "Road Grid 250K (float 10^6 span)",
        500,
        500,
        WeightRegime::WideFloat1e6,
        7,
    );
    bench_grid_workload("Road Grid 500K (int [1..100])", 1000, 500, WeightRegime::Int100, 5);
    bench_grid_workload(
        "Road Grid 500K (unif [0,100))",
        1000,
        500,
        WeightRegime::UniformFloat100,
        5,
    );
    bench_grid_workload(
        "Road Grid 500K (float 10^6 span)",
        1000,
        500,
        WeightRegime::WideFloat1e6,
        5,
    );
    bench_random_workload(
        "Random 200K m=1M (int [1..100])",
        200_000,
        1_000_000,
        WeightRegime::Int100,
        90.0,
        7,
    );
    bench_random_workload(
        "Random 200K m=1M (unif [0,100))",
        200_000,
        1_000_000,
        WeightRegime::UniformFloat100,
        90.0,
        7,
    );
    bench_random_workload(
        "Random 500K m=2.5M (int [1..100])",
        500_000,
        2_500_000,
        WeightRegime::Int100,
        80.0,
        5,
    );
    bench_random_workload(
        "Random 500K m=2.5M (unif [0,100))",
        500_000,
        2_500_000,
        WeightRegime::UniformFloat100,
        80.0,
        5,
    );
}
