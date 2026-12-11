//! Render passes: the seam that lets a new rendering technique slot into the
//! graph without the renderer knowing it exists.
//!
//! A pass declares its name, what it reads, what it writes and where in the
//! graph it sits; [`order_passes`] topologically orders the declared passes
//! and reports a cycle by name.
//!
//! STATUS: this seam is not yet wired into the frame. `Renderer::run_passes`
//! exists but has no caller in the render path, and [`PassContext`] carries
//! no device, queue or encoder — a registered pass could not draw even if it
//! ran. Until that lands, the built-in passes are the only ones that run, and
//! adding a technique is not "one file and one `add_pass` call".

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
        };
        p.execute(&mut ctx);
        p.execute(&mut ctx);
        assert_eq!(p.runs.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert_eq!(ctx.name, "null");
    }

    #[test]
    fn parallel_with_defaults_to_false() {
        let a = NullPass::new("a", PassStage::Screen);
        let b = NullPass::new("b", PassStage::Screen);
        assert!(!a.parallel_with(&b));
    }
}
