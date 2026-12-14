//! Render passes: the seam that lets a new rendering technique slot into the
//! graph without the renderer knowing it exists.
//!
//! A pass declares its name, what it reads, what it writes and where in the
//! graph it sits; [`order_passes`] topologically orders the declared passes
//! and reports a cycle by name.
//!
//! STATUS: wired. `Renderer::render` runs the registered passes at their
//! declared stage boundaries (stage rank first, registration order within a
//! stage) through [`run_passes_at_stage`], and [`PassContext::render`] carries
//! the frame's device, queue, encoder and final target — a pass can draw.
//! [`crate::render::renderer::Renderer::run_passes`] remains for driving
//! passes directly (its context carries no GPU resources). With no pass
//! registered the frame path does no extra work and stays byte-identical.

use crate::math::{Mat4, Vec2};

/// Where a pass sits in the frame, which decides what it may read and write.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PassStage {
    /// Depth only, before anything is coloured.
    Shadow,
    /// The background, drawn before geometry.
    Sky,
    /// Geometry, lit.
    Scene,
    /// Lighting accumulation and culling.
    Lighting,
    /// Screen-space effects after the scene.
    Screen,
    /// Final colour operations before presentation.
    Present,
    /// Debug drawing on top of everything.
    Overlay,
}

impl PassStage {
    /// Stamps order earlier stages first, so a sort by stage is stable.
    pub fn rank(self) -> u8 {
        match self {
            PassStage::Shadow => 0,
            PassStage::Sky => 1,
            PassStage::Scene => 2,
            PassStage::Lighting => 3,
            PassStage::Screen => 4,
            PassStage::Present => 5,
            PassStage::Overlay => 6,
        }
    }
}

/// What a pass hands to the next one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PassTarget {
    HalfResA,
    HalfResB,
    FullRes,
    Swapchain,
}

/// The GPU resources a pass needs to draw this frame, built by the renderer
/// at each stage boundary. A pass that needs nothing ignores it (the field is
/// `Option` on [`PassContext`] so a directly-driven context —
/// [`crate::render::renderer::Renderer::run_passes`] — can carry none).
///
/// The encoder is the frame's command encoder at the boundary for the
/// pre-submit stages (`Shadow`..`Screen`), and a dedicated encoder for the
/// post-submit stages (`Present`, `Overlay`), which the renderer submits
/// after the frame encoder. `target` is always the final frame target — the
/// swapchain texture windowed, the offscreen target headless — so a pass
/// draws on top of everything drawn before it.
pub struct PassRender<'a> {
    /// The frame's device.
    pub device: &'a wgpu::Device,
    /// The frame's queue.
    pub queue: &'a wgpu::Queue,
    /// The frame's command encoder, at this stage's boundary.
    pub encoder: &'a mut wgpu::CommandEncoder,
    /// The final frame target (swapchain or offscreen view).
    pub target: &'a wgpu::TextureView,
    /// The target's pixel format — a pipeline's color format must match it.
    pub target_format: wgpu::TextureFormat,
    /// The target's width in pixels.
    pub width: u32,
    /// The target's height in pixels.
    pub height: u32,
}

/// Everything a pass is given when it runs.
///
/// The renderer fills this in; a pass reads what it declared and writes what it
/// declared. Nothing else is reachable, which is what keeps passes composable.
pub struct PassContext<'a> {
    /// Frame-accurate timing.
    pub time: f32,
    /// The frame number.
    pub frame: u64,
    /// The camera this frame's view was built from.
    pub camera: crate::render::backend::Camera,
    /// View-projection, for projecting into screen space.
    pub view_proj: Mat4,
    /// Inverse view-projection, for unprojecting.
    pub inv_view_proj: Mat4,
    /// Screen size in pixels.
    pub screen: Vec2,
    /// The pass's own name, for logging.
    pub name: &'static str,
    /// Whether the frame is headless.
    pub headless: bool,
    /// Scratch space a pass may reuse across frames without allocating.
    pub scratch: &'a mut Vec<u8>,
    /// The frame's GPU resources, when the pass runs inside the frame path.
    /// `None` for a context built by a direct [`Renderer::run_passes`] driver.
    pub render: Option<PassRender<'a>>,
}

/// Run every enabled pass that declares `stage`, in registration order
/// (the slice's own order — stage ties break by declaration). The frame path
/// calls this at each stage boundary; [`Renderer::run_passes`] calls it once
/// per stage over the whole list.
pub fn run_passes_at_stage(
    passes: &mut [Box<dyn RenderPass>],
    stage: PassStage,
    ctx: &mut PassContext,
) {
    let order: Vec<usize> = (0..passes.len())
        .filter(|i| passes[*i].stage() == stage)
        .collect();
    for i in order {
        if passes[i].enabled() {
            passes[i].execute(ctx);
        }
    }
}

/// One rendering technique.
pub trait RenderPass: Send + Sync {
    /// Stable name, used in the graph and the profiler.
    fn name(&self) -> &'static str;
    /// Where in the frame this pass runs.
    fn stage(&self) -> PassStage;
    /// Texture names this pass reads.
    fn inputs(&self) -> &[String];
    /// Texture names this pass writes.
    fn outputs(&self) -> &[String];
    /// True when the pass can run in parallel with another that shares no
    /// texture. The default is conservative: never.
    fn parallel_with(&self, _other: &dyn RenderPass) -> bool {
        false
    }
    /// Run the pass.
    fn execute(&mut self, ctx: &mut PassContext);
    /// True when the pass is enabled for this frame.
    fn enabled(&self) -> bool {
        true
    }
}

/// A pass that does nothing, used as a placeholder and in tests.
pub struct NullPass {
    pub name: &'static str,
    pub stage: PassStage,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub runs: std::sync::atomic::AtomicUsize,
}

impl NullPass {
    pub fn new(name: &'static str, stage: PassStage) -> NullPass {
        NullPass {
            name,
            stage,
            inputs: Vec::new(),
            outputs: Vec::new(),
            runs: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

impl RenderPass for NullPass {
    fn name(&self) -> &'static str {
        self.name
    }
    fn stage(&self) -> PassStage {
        self.stage
    }
    fn inputs(&self) -> &[String] {
        &self.inputs
    }
    fn outputs(&self) -> &[String] {
        &self.outputs
    }
    fn execute(&mut self, _ctx: &mut PassContext) {
        self.runs.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Order a list of passes by stage, then by declaration, and report a cycle
/// when two passes read and write the same texture in both directions.
pub fn order_passes(passes: &mut [Box<dyn RenderPass>]) -> Result<Vec<usize>, Vec<String>> {
    let n = passes.len();
    // Stage first, declaration order second: a stable sort by (rank, index).
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|i| (passes[*i].stage().rank(), *i));

    // Cycle detection over the read/write edges.
    let mut graph: Vec<Vec<usize>> = vec![Vec::new(); n];
    for a in 0..n {
        for b in 0..n {
            if a == b {
                continue;
            }
            let a_writes = passes[a].outputs();
            let b_reads = passes[b].inputs();
            if a_writes.iter().any(|w| b_reads.contains(w)) {
                graph[a].push(b);
            }
        }
    }
    // White/grey/black DFS.
    let mut state = vec![0u8; n];
    let mut stack: Vec<String> = Vec::new();
    for start in 0..n {
        if state[start] != 0 {
            continue;
        }
        let mut work = vec![(start, false)];
        while let Some((node, visited)) = work.pop() {
            if visited {
                state[node] = 2;
                stack.pop();
                continue;
            }
            if state[node] == 2 {
                continue;
            }
            if state[node] == 1 {
                stack.push(passes[node].name().to_string());
                return Err(stack.clone());
            }
            state[node] = 1;
            stack.push(passes[node].name().to_string());
            work.push((node, true));
            for next in &graph[node] {
                if state[*next] == 0 {
                    work.push((*next, false));
                } else if state[*next] == 1 {
                    stack.push(passes[node].name().to_string());
                    return Err(stack.clone());
                }
            }
        }
    }

    Ok(order)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NamedPass {
        name: &'static str,
        stage: PassStage,
        inputs: Vec<String>,
        outputs: Vec<String>,
    }

    impl RenderPass for NamedPass {
        fn name(&self) -> &'static str {
            self.name
        }
        fn stage(&self) -> PassStage {
            self.stage
        }
        fn inputs(&self) -> &[String] {
            &self.inputs
        }
        fn outputs(&self) -> &[String] {
            &self.outputs
        }
        fn execute(&mut self, _ctx: &mut PassContext) {}
    }

    fn s(name: &'static str, stage: PassStage, ins: &[&str], outs: &[&str]) -> Box<dyn RenderPass> {
        Box::new(NamedPass {
            name,
            stage,
            inputs: ins.iter().map(|s| s.to_string()).collect(),
            outputs: outs.iter().map(|s| s.to_string()).collect(),
        })
    }

    #[test]
    fn stages_rank_in_frame_order() {
        assert!(PassStage::Shadow.rank() < PassStage::Sky.rank());
        assert!(PassStage::Sky.rank() < PassStage::Scene.rank());
        assert!(PassStage::Scene.rank() < PassStage::Lighting.rank());
        assert!(PassStage::Lighting.rank() < PassStage::Screen.rank());
        assert!(PassStage::Screen.rank() < PassStage::Present.rank());
        assert!(PassStage::Present.rank() < PassStage::Overlay.rank());
    }

    #[test]
    fn order_passes_sorts_by_stage_then_declaration() {
        let mut passes = vec![
            s("overlay", PassStage::Overlay, &[], &[]),
            s("scene", PassStage::Scene, &[], &["scene"]),
            s("shadow", PassStage::Shadow, &[], &["shadow"]),
            s("sky", PassStage::Sky, &[], &["sky"]),
            s("post", PassStage::Present, &["scene"], &[]),
        ];
        let order = order_passes(&mut passes).unwrap();
        let names: Vec<&str> = order.iter().map(|i| passes[*i].name()).collect();
        assert_eq!(names, vec!["shadow", "sky", "scene", "post", "overlay"]);
    }

    #[test]
    fn order_passes_detects_a_cycle() {
        let mut passes = vec![
            s("a", PassStage::Screen, &["b"], &["a"]),
            s("b", PassStage::Screen, &["a"], &["b"]),
        ];
        let err = order_passes(&mut passes).unwrap_err();
        assert!(err.len() >= 2, "{err:?}");
        assert!(err.contains(&"a".to_string()) || err.contains(&"b".to_string()));
    }

    #[test]
    fn order_passes_accepts_a_chain() {
        let mut passes = vec![
            s("c", PassStage::Present, &["b"], &[]),
            s("a", PassStage::Scene, &[], &["a"]),
            s("b", PassStage::Screen, &["a"], &["b"]),
        ];
        let order = order_passes(&mut passes).unwrap();
        assert_eq!(order.len(), 3);
        // a before b before c by stage.
        let pos = |n: &str| order.iter().position(|i| passes[*i].name() == n).unwrap();
        assert!(pos("a") < pos("b"));
        assert!(pos("b") < pos("c"));
    }

    #[test]
    fn null_pass_counts_its_runs() {
        let mut p = NullPass::new("null", PassStage::Screen);
        assert_eq!(p.runs.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert!(p.enabled());
        assert!(p.inputs().is_empty());
        assert!(p.outputs().is_empty());
        let mut ctx = PassContext {
            time: 0.0,
            frame: 0,
            camera: crate::render::backend::Camera::new(crate::math::Vec3::ZERO, 0.0, 0.0, 1.0),
            view_proj: Mat4::IDENTITY,
            inv_view_proj: Mat4::IDENTITY,
            screen: Vec2::new(1280.0, 720.0),
            name: "null",
            headless: true,
            scratch: &mut Vec::new(),
            render: None,
        };
        p.execute(&mut ctx);
        p.execute(&mut ctx);
        assert_eq!(p.runs.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert_eq!(ctx.name, "null");
        assert!(ctx.render.is_none());
    }

    /// The frame path's stage dispatcher: only the passes declaring the stage
    /// run, in registration order; disabled passes are skipped.
    #[test]
    fn run_passes_at_stage_runs_only_the_matching_stage_in_order() {
        struct Counting {
            name: &'static str,
            stage: PassStage,
            runs: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        }
        impl RenderPass for Counting {
            fn name(&self) -> &'static str {
                self.name
            }
            fn stage(&self) -> PassStage {
                self.stage
            }
            fn inputs(&self) -> &[String] {
                &[]
            }
            fn outputs(&self) -> &[String] {
                &[]
            }
            fn execute(&mut self, _ctx: &mut PassContext) {
                self.runs.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        }
        struct Off;
        impl RenderPass for Off {
            fn name(&self) -> &'static str {
                "off"
            }
            fn stage(&self) -> PassStage {
                PassStage::Screen
            }
            fn inputs(&self) -> &[String] {
                &[]
            }
            fn outputs(&self) -> &[String] {
                &[]
            }
            fn execute(&mut self, _ctx: &mut PassContext) {
                panic!("a disabled pass must not run");
            }
            fn enabled(&self) -> bool {
                false
            }
        }
        let b = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let a = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let screen = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut passes: Vec<Box<dyn RenderPass>> = vec![
            Box::new(Counting {
                name: "overlay_b",
                stage: PassStage::Overlay,
                runs: std::sync::Arc::clone(&b),
            }),
            Box::new(Counting {
                name: "screen",
                stage: PassStage::Screen,
                runs: std::sync::Arc::clone(&screen),
            }),
            Box::new(Counting {
                name: "overlay_a",
                stage: PassStage::Overlay,
                runs: std::sync::Arc::clone(&a),
            }),
            Box::new(Off),
        ];
        let mut scratch = Vec::new();
        let mut ctx = PassContext {
            time: 0.0,
            frame: 0,
            camera: crate::render::backend::Camera::new(crate::math::Vec3::ZERO, 0.0, 0.0, 1.0),
            view_proj: Mat4::IDENTITY,
            inv_view_proj: Mat4::IDENTITY,
            screen: Vec2::new(64.0, 48.0),
            name: "frame",
            headless: true,
            scratch: &mut scratch,
            render: None,
        };
        run_passes_at_stage(&mut passes, PassStage::Overlay, &mut ctx);
        assert_eq!(a.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(b.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(screen.load(std::sync::atomic::Ordering::SeqCst), 0);
        // The Screen stage runs its enabled pass; `Off` is disabled and its
        // execute panics — no panic proves it was skipped.
        run_passes_at_stage(&mut passes, PassStage::Screen, &mut ctx);
        assert_eq!(
            screen.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "the enabled Screen pass ran"
        );
        assert_eq!(
            a.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "other stages untouched"
        );
    }

    #[test]
    fn parallel_with_defaults_to_false() {
        let a = NullPass::new("a", PassStage::Screen);
        let b = NullPass::new("b", PassStage::Screen);
        assert!(!a.parallel_with(&b));
    }
}
