// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Graph visualizer.
//!
//! Compiled only behind the `viz` feature (`--features viz`). Every realized
//! graph adds one tab to a web page served at `0.0.0.0:4242`. The tab shows
//! the scheduled command queue as an interactive graph; clicking a kernel shows its
//! pre-linearize IR (`ZYX_DEBUG=4` view), optimized IR (`ZYX_DEBUG=8` view)
//! and generated source code (`ZYX_DEBUG=16` view).
//!
//! Kernels are captured during generation (right after compilation), because
//! optimized kernels are transient. The capture holds both the pre-linearize
//! kernel (`ZYX_DEBUG=4` view) and the autotune winner kernel, which is the
//! optimized IR (`ZYX_DEBUG=8` view); the generated code is derived lazily on
//! request from the winner.
mod page;
mod server;

use crate::{
    Map,
    backend::{Cmd, Dev, DeviceInfo, ProgramId},
    graph::Graph,
    kernel::{Kernel, Op, OpId, PTXOp, SpirvOp},
    runtime::Runtime,
};
use std::sync::{Arc, Mutex, OnceLock};

/// Base offset for kernel node ids in the plan visualization, so they never
/// collide with class node ids (which are raw `ClassId`s).
const LAUNCH_NODE_BASE: usize = 1 << 30;

/// A kernel captured during generation together with everything needed to
/// show the optimized IR (`ZYX_DEBUG=8` view) and the generated source code.
#[derive(Clone)]
pub(crate) struct KernelCapture {
    /// Pre-linearize kernel (`ZYX_DEBUG=4` view).
    pub(crate) sched_kernel: Kernel,
    /// Winner kernel of the autotune search for this program.
    pub(crate) winner: Kernel,
    /// Program this capture belongs to (joins `VizData.lanes` at serve time).
    pub(crate) program: ProgramId,
    /// Measured autotune time in nanoseconds.
    pub(crate) nanos: u64,
    /// Device info of the device this program was compiled for.
    pub(crate) dev_info: Arc<DeviceInfo>,
    /// Human readable device kind ("CUDA", "OpenCL", ...).
    pub(crate) device_label: &'static str,
    /// CUDA compute capability (for PTX codegen).
    pub(crate) cc: Option<[i32; 2]>,
    /// Whether the C backend was compiled with OpenMP support.
    pub(crate) has_openmp: bool,
}

/// One node of the plan visualization.
pub(crate) struct PlanNode {
    id: usize,
    label: String,
    /// Index into `GraphViz::kernels`, or `-1` for non-kernel nodes.
    kernel: i64,
}

/// One realized graph: plan structure plus captured kernels.
pub(crate) struct GraphViz {
    name: String,
    nodes: Vec<PlanNode>,
    edges: Vec<(usize, usize, String)>,
    kernels: Vec<Option<KernelCapture>>,
}

/// Shared visualizer state.
pub(crate) struct VizData {
    graphs: Vec<GraphViz>,
    /// Staged captures keyed by program id, moved into graphs on snapshot.
    staged: Map<ProgramId, KernelCapture>,
    /// Execution lane (queue/stream index within the device) per program,
    /// recorded when the plan replays — after snapshot moved captures into
    /// graphs, so lanes join at serve time via `KernelCapture.program`.
    /// Single-lane backends report 0.
    lanes: Map<ProgramId, usize>,
}

/// Handle to the visualizer state. Stored as `Runtime::graph_viz`.
/// Cheap to construct (no allocation until first capture).
pub struct Viz {
    inner: OnceLock<Arc<Mutex<VizData>>>,
}

impl Viz {
    /// Create an inactive visualizer handle.
    pub const fn new() -> Self {
        Self { inner: OnceLock::new() }
    }

    fn data(&self) -> Arc<Mutex<VizData>> {
        self.inner
            .get_or_init(|| {
                let data = Arc::new(Mutex::new(VizData { graphs: Vec::new(), staged: Map::default(), lanes: Map::default() }));
                {
                    let data = Arc::clone(&data);
                    std::thread::Builder::new()
                        .name("zyx-viz".to_string())
                        .spawn(move || server::run(data))
                        .expect("failed to spawn zyx-viz server thread");
                };
                data
            })
            .clone()
    }

    /// Stage a kernel captured right after it was compiled into `program`.
    pub(crate) fn record(&self, program_id: ProgramId, cap: KernelCapture) {
        self.data().lock().unwrap().staged.insert(program_id, cap);
    }

    /// Record the execution lane of `program` (queue/stream index within its
    /// device). Called with the plan's static assignment when it replays.
    pub(crate) fn record_lane(&self, program: ProgramId, lane: usize) {
        self.data().lock().unwrap().lanes.insert(program, lane);
    }

    /// Add one tab for the queue compiled from `graph`.
    pub(crate) fn snapshot(&self, rt: &Runtime, graph: &Graph, cmds: &[Cmd]) {
        let data = self.data();
        let mut d = data.lock().unwrap();
        let name = format!("graph {}", d.graphs.len());

        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let mut seen_edges = crate::Set::default();
        let mut class_nodes: Map<OpId, usize> = Map::default();
        let mut kernels = Vec::new();

        let class_node = |cid: OpId, nodes: &mut Vec<PlanNode>, class_nodes: &mut Map<OpId, usize>| -> usize {
            *class_nodes.entry(cid).or_insert_with(|| {
                let id = usize::from(cid);
                nodes.push(PlanNode { id, label: class_label(rt, cid), kernel: -1 });
                id
            })
        };

        for cmd in cmds {
            let Cmd::Launch { program, args, outputs } = cmd else {
                continue;
            };
            let kid = kernels.len();
            let (label, captured) = match d.staged.get(program) {
                Some(cap) => (format!("kernel {kid}\n{}", cap.device_label), Some(cap)),
                None => ("kernel".to_string(), None),
            };
            kernels.push(captured.map(|cap| KernelCapture {
                sched_kernel: cap.sched_kernel.clone(),
                winner: cap.winner.clone(),
                program: cap.program,
                nanos: cap.nanos,
                dev_info: cap.dev_info.clone(),
                device_label: cap.device_label,
                cc: cap.cc,
                has_openmp: cap.has_openmp,
            }));
            let launch_id = LAUNCH_NODE_BASE + kid;
            nodes.push(PlanNode { id: launch_id, label, kernel: kid as i64 });
            for &(c, _, _) in outputs {
                let to = class_node(c, &mut nodes, &mut class_nodes);
                if seen_edges.insert((launch_id, to)) {
                    edges.push((launch_id, to, "store".to_string()));
                }
            }
            for &c in args {
                if outputs.iter().any(|&(o, _, _)| o == c) {
                    continue;
                }
                let from = class_node(c, &mut nodes, &mut class_nodes);
                if seen_edges.insert((from, launch_id)) {
                    edges.push((from, launch_id, "load".to_string()));
                }
            }
        }

        d.staged.clear();
        d.graphs.push(GraphViz { name, nodes, edges, kernels });
    }
}

/// Label for a class node: id, dtype and resolved shape dims.
fn class_label(rt: &Runtime, cid: OpId) -> String {
    let dtype = rt.class_dtype(cid);
    let shape: Vec<String> = rt.class_shape(cid).iter().map(|&d| dim_label(rt, d)).collect();
    format!("c{}\n{:?} {}", cid.0, dtype, shape.join("x"))
}

/// Resolve a dim class to its constant value, or "?" if dynamic.
fn dim_label(rt: &Runtime, dim: OpId) -> String {
    let Some(nid) = rt.class_nodes(dim).next() else {
        return "?".to_string();
    };
    match &rt.ops[nid].op {
        Op::Const(value) => match value.as_dim() {
            Some(v) => v.to_string(),
            None => "?".to_string(),
        },
        _ => "?".to_string(),
    }
}

/// Codegen target selectable in the web UI dropdown.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Target {
    CudaC,
    Ptx,
    OpenCL,
    C,
    Spirv,
}

impl Target {
    /// All targets in dropdown order.
    pub(crate) const ALL: [Self; 5] = [Self::CudaC, Self::Ptx, Self::OpenCL, Self::C, Self::Spirv];

    /// Query-parameter name of this target.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::CudaC => "cuda",
            Self::Ptx => "ptx",
            Self::OpenCL => "opencl",
            Self::C => "c",
            Self::Spirv => "spirv",
        }
    }

    /// Parse a query-parameter name.
    pub(crate) fn from_str(s: &str) -> Option<Self> {
        match s {
            "cuda" => Some(Self::CudaC),
            "ptx" => Some(Self::Ptx),
            "opencl" => Some(Self::OpenCL),
            "c" => Some(Self::C),
            "spirv" => Some(Self::Spirv),
            _ => None,
        }
    }
}

/// The optimized kernel (`ZYX_DEBUG=8` view): the winner kernel stored by the
/// autotune search when the program was compiled.
fn derive_optimized(cap: &KernelCapture) -> Kernel {
    cap.winner.clone()
}

/// Generate the source code for `target` from the derived optimized kernel.
/// Errors are rendered into the returned string (the UI shows them inline).
pub(crate) fn generate_source(cap: &KernelCapture, target: Target) -> String {
    let mut kernel = derive_optimized(cap);
    // `C`, `CudaC` and `OpenCL` all read back the source the render embedded.
    let render_source = |kernel: &mut Kernel, dev: Dev| -> String {
        kernel.dev = dev;
        kernel.dev_info = match dev.info() {
            Ok(info) => Some(info),
            Err(e) => return format!("device info failed: {e:?}"),
        };
        match kernel.render() {
            Ok(rendered) => {
                let mut op_id = rendered.head;
                while !op_id.is_null() {
                    match &rendered.ops[op_id].op {
                        Op::Source(src) => return src.as_str().to_string(),
                        Op::PTX(ptx) => match ptx.as_ref() {
                            PTXOp::Bytes(bytes) => return String::from_utf8_lossy(bytes).into_owned(),
                            // Non-portable instruction in the kernel IR, not a
                            // rendered payload: nothing to show as source.
                            PTXOp::VLdMatrix { .. }
                            | PTXOp::LdMatrix { .. }
                            | PTXOp::Prmt { .. }
                            | PTXOp::Dp4a { .. }
                            | PTXOp::CvtaShared { .. }
                            | PTXOp::SharedBase { .. }
                            | PTXOp::LdShared { .. }
                            | PTXOp::StShared { .. }
                            | PTXOp::CvtRni { .. } => {}
                        },
                        _ => {}
                    }
                    op_id = rendered.next_op(op_id);
                }
                "render produced no Source".to_string()
            }
            Err(e) => format!("render failed: {e:?}"),
        }
    };
    match target {
        Target::Ptx => {
            if cap.cc.is_none() {
                return "PTX requires a CUDA device (no compute capability recorded).".to_string();
            }
            match kernel.generate_ptx("zyx_viz") {
                Ok((ptx, _)) => String::from_utf8_lossy(&ptx).into_owned(),
                Err(e) => format!("generate_ptx failed: {e:?}"),
            }
        }
        Target::C => render_source(&mut kernel, Dev::C),
        Target::CudaC => match Dev::all().into_iter().find(|d| matches!(d, Dev::Cuda(_))) {
            Some(dev) => render_source(&mut kernel, dev),
            None => "CUDA render needs a CUDA device (none available).".to_string(),
        },
        Target::OpenCL => match Dev::all().into_iter().find(|d| matches!(d, Dev::OpenCL(_))) {
            Some(dev) => render_source(&mut kernel, dev),
            None => "OpenCL render needs an OpenCL device (none available).".to_string(),
        },
        Target::Spirv => {
            let Some(dev) = Dev::all().into_iter().find(|d| matches!(d, Dev::Vulkan(_))) else {
                return "SPIR-V render needs a Vulkan device (none available).".to_string();
            };
            kernel.dev = dev;
            kernel.dev_info = match dev.info() {
                Ok(info) => Some(info),
                Err(e) => return format!("device info failed: {e:?}"),
            };
            match kernel.render() {
                Ok(rendered) => {
                    let mut op_id = rendered.head;
                    while !op_id.is_null() {
                        if let Op::Spirv(spv) = &rendered.ops[op_id].op
                            && let SpirvOp::WordBytes(words) = spv.as_ref()
                        {
                            return crate::codegen::spirv::debug_string(words);
                        }
                        op_id = rendered.next_op(op_id);
                    }
                    "render produced no SPIR-V".to_string()
                }
                Err(e) => format!("render failed: {e:?}"),
            }
        }
    }
}
