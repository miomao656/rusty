//! A declarative render graph: named passes, named textures, and the
//! dependency order the renderer derives from them.
//!
//! The graph is data, so the renderer can ask what a pass reads and writes
//! instead of hard-coding it, and so two passes that touch disjoint textures
//! can be submitted together. [`default_graph`] is the chain the renderer runs:
//! shadow, sky, scene, clustered lighting, the post chain, then the overlay.

/// What a pass does, which is what decides the pipeline it binds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphPassKind {
    /// Directional shadow map, depth only.
    Shadow,
    /// Atmospheric sky and IBL into the scene target.
    Sky,
    /// The lit scene geometry.
    Scene,
    /// Clustered light tiling, a compute pass.
    Cluster,
    /// Anything in the post chain.
    Post,
    /// The 2D overlay: HUD, gizmos, debug text.
    Overlay,
    /// A ray-traced shadow, reflection or GI resolve.
    RayTracing,
}

/// One pass of the graph.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphPass {
    pub name: String,
    /// Texture names this pass samples.
    pub inputs: Vec<String>,
    /// Texture names this pass writes.
    pub outputs: Vec<String>,
    pub kind: GraphPassKind,
}

/// A texture the graph passes between itself.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphTexture {
    pub name: String,
    pub format: wgpu::TextureFormat,
    /// True when the texture is half the size of the swapchain.
    pub half_res: bool,
    /// True for a depth or depth-stencil target.
    pub depth: bool,
    /// MSAA sample count; 1 is a single sample.
    pub samples: u32,
}

/// A whole frame: the passes and the textures they hand to each other.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RenderGraph {
    pub passes: Vec<GraphPass>,
    pub textures: Vec<GraphTexture>,
}

impl RenderGraph {
    pub fn new() -> RenderGraph {
        RenderGraph {
            passes: Vec::new(),
            textures: Vec::new(),
        }
    }

    /// Add a texture the graph passes between passes.
    pub fn add_texture(&mut self, t: GraphTexture) {
        self.textures.push(t);
    }

    /// Add a pass.
    pub fn add_pass(&mut self, p: GraphPass) {
        self.passes.push(p);
    }

    /// Topologically order the passes; a cycle is an error naming the passes.
    ///
    /// A pass depends on every pass that writes a texture it reads. Ties are
    /// broken by pass index, so the order is stable for a given graph. The
    /// error lists the names of the passes left in the cycle, in pass order.
    pub fn order(&self) -> Result<Vec<usize>, Vec<String>> {
        let count = self.passes.len();
        // predecessors[i] holds the passes that must run before pass i.
        let mut predecessors: Vec<Vec<usize>> = vec![Vec::new(); count];
        for (q, pass) in self.passes.iter().enumerate() {
            for (p, other) in self.passes.iter().enumerate() {
                if p == q {
                    continue;
                }
                let written = other.outputs.iter().any(|o| pass.inputs.contains(o));
                if written && !predecessors[q].contains(&p) {
                    predecessors[q].push(p);
                }
            }
        }

        let mut placed = vec![false; count];
        let mut order = Vec::with_capacity(count);
        while order.len() < count {
            // Take the lowest-index pass whose dependencies are all placed.
            let Some(next) =
                (0..count).find(|i| !placed[*i] && predecessors[*i].iter().all(|p| placed[*p]))
            else {
                break;
            };
            placed[next] = true;
            order.push(next);
        }

        if order.len() == count {
            return Ok(order);
        }
        let cyclic: Vec<String> = (0..count)
            .filter(|i| !placed[*i])
            .map(|i| self.passes[i].name.clone())
            .collect();
        Err(cyclic)
    }

    /// Every texture a pass reads and writes.
    pub fn pass_io(&self, index: usize) -> (Vec<String>, Vec<String>) {
        match self.passes.get(index) {
            Some(pass) => (pass.inputs.clone(), pass.outputs.clone()),
            None => (Vec::new(), Vec::new()),
        }
    }

    /// True when a pass can run in parallel with `other`.
    ///
    /// Two passes conflict when one writes a texture the other reads or writes.
    /// Two passes that only read the same texture can run together, and so can
    /// two that share nothing at all.
    pub fn can_parallel(&self, a: usize, b: usize) -> bool {
        if a == b {
            return false;
        }
        let (Some(pa), Some(pb)) = (self.passes.get(a), self.passes.get(b)) else {
            return false;
        };
        for texture in pa.outputs.iter().chain(pb.outputs.iter()) {
            if pa.inputs.contains(texture) || pb.inputs.contains(texture) {
                return false;
            }
        }
        true
    }
}

/// Append a texture to `graph`.
fn add_texture(
    graph: &mut RenderGraph,
    name: &str,
    format: wgpu::TextureFormat,
    half_res: bool,
    depth: bool,
    samples: u32,
) {
    graph.add_texture(GraphTexture {
        name: name.to_string(),
        format,
        half_res,
        depth,
        samples,
    });
}

/// Append a pass to `graph`.
fn add_pass(
    graph: &mut RenderGraph,
    name: &str,
    kind: GraphPassKind,
    inputs: &[&str],
    outputs: &[&str],
) {
    graph.add_pass(GraphPass {
        name: name.to_string(),
        inputs: inputs.iter().map(|s| s.to_string()).collect(),
        outputs: outputs.iter().map(|s| s.to_string()).collect(),
        kind,
    });
}

/// The default graph the renderer runs: shadow, sky, scene, cluster, post chain,
/// overlay.
///
/// `width` and `height` decide whether the bloom targets can be half
/// resolution: a target smaller than two pixels in either axis has no
/// half-resolution level, so those passes stay full resolution.
pub fn default_graph(width: u32, height: u32) -> RenderGraph {
    let mut graph = RenderGraph::new();
    let half_res = width >= 2 && height >= 2;

    add_texture(
        &mut graph,
        "shadow_map",
        wgpu::TextureFormat::Depth32Float,
        false,
        true,
        1,
    );
    add_texture(
        &mut graph,
        "scene_msaa",
        wgpu::TextureFormat::Rgba16Float,
        false,
        false,
        4,
    );
    add_texture(
        &mut graph,
        "scene_color",
        wgpu::TextureFormat::Rgba16Float,
        false,
        false,
        1,
    );
    add_texture(
        &mut graph,
        "scene_depth",
        wgpu::TextureFormat::Depth32Float,
        false,
        true,
        4,
    );
    add_texture(
        &mut graph,
        "cluster_tiles",
        wgpu::TextureFormat::Rgba16Float,
        half_res,
        false,
        1,
    );
    add_texture(
        &mut graph,
        "bloom_a",
        wgpu::TextureFormat::Rgba16Float,
        half_res,
        false,
        1,
    );
    add_texture(
        &mut graph,
        "bloom_b",
        wgpu::TextureFormat::Rgba16Float,
        half_res,
        false,
        1,
    );
    add_texture(
        &mut graph,
        "bloom_result",
        wgpu::TextureFormat::Rgba16Float,
        half_res,
        false,
        1,
    );
    // The swapchain format comes from the surface at runtime; this is the
    // format every backend in this engine presents with.
    add_texture(
        &mut graph,
        "swapchain",
        wgpu::TextureFormat::Bgra8UnormSrgb,
        false,
        false,
        1,
    );

    add_pass(
        &mut graph,
        "shadow",
        GraphPassKind::Shadow,
        &[],
        &["shadow_map"],
    );
    add_pass(&mut graph, "sky", GraphPassKind::Sky, &[], &["scene_msaa"]);
    add_pass(
        &mut graph,
        "scene",
        GraphPassKind::Scene,
        &["shadow_map"],
        &["scene_msaa", "scene_depth", "scene_color"],
    );
    add_pass(
        &mut graph,
        "cluster",
        GraphPassKind::Cluster,
        &["scene_depth"],
        &["cluster_tiles"],
    );
    add_pass(
        &mut graph,
        "post_bright",
        GraphPassKind::Post,
        &["scene_color"],
        &["bloom_a"],
    );
    add_pass(
        &mut graph,
        "post_blur_h",
        GraphPassKind::Post,
        &["bloom_a"],
        &["bloom_b"],
    );
    add_pass(
        &mut graph,
        "post_blur_v",
        GraphPassKind::Post,
        &["bloom_b"],
        &["bloom_result"],
    );
    add_pass(
        &mut graph,
        "post_composite",
        GraphPassKind::Post,
        &["scene_color", "bloom_result", "cluster_tiles"],
        &["swapchain"],
    );
    add_pass(
        &mut graph,
        "overlay",
        GraphPassKind::Overlay,
        &["swapchain"],
        &[],
    );

    graph
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Index of the first pass of a given kind in the resolved order.
    #[test]
    fn default_graph_orders_the_frame() {
        let graph = default_graph(1920, 1080);
        let order = graph.order().expect("the default graph is acyclic");
        assert_eq!(order.len(), graph.passes.len());

        // Shadow before sky before scene before cluster before post before
        // overlay, in the resolved order rather than the insertion order.
        let position = |kind: GraphPassKind| {
            order
                .iter()
                .position(|i| graph.passes[*i].kind == kind)
                .unwrap_or_else(|| panic!("no {:?} pass in the order", kind))
        };
        let shadow = position(GraphPassKind::Shadow);
        let sky = position(GraphPassKind::Sky);
        let scene = position(GraphPassKind::Scene);
        let cluster = position(GraphPassKind::Cluster);
        let post = position(GraphPassKind::Post);
        let overlay = position(GraphPassKind::Overlay);
        assert!(shadow < sky, "{shadow} !< {sky}");
        assert!(sky < scene, "{sky} !< {scene}");
        assert!(scene < cluster, "{scene} !< {cluster}");
        assert!(cluster < post, "{cluster} !< {post}");
        assert!(post < overlay, "{post} !< {overlay}");
        // The whole post chain sits between the cluster pass and the overlay.
        let post_count = graph
            .passes
            .iter()
            .filter(|p| p.kind == GraphPassKind::Post)
            .count();
        assert_eq!(post_count, 4, "bright, two blurs, composite");
        let posts: Vec<usize> = graph
            .passes
            .iter()
            .enumerate()
            .filter(|(_, p)| p.kind == GraphPassKind::Post)
            .map(|(i, _)| order.iter().position(|o| *o == i).unwrap())
            .collect();
        assert_eq!(posts.len(), post_count);
        assert!(!posts.is_empty());
        assert!(posts[0] > cluster && posts[posts.len() - 1] < overlay);
        // Every texture a pass names actually exists in the graph.
        for pass in &graph.passes {
            for name in pass.inputs.iter().chain(pass.outputs.iter()) {
                assert!(
                    graph.textures.iter().any(|t| &t.name == name),
                    "{} names unknown texture {name}",
                    pass.name
                );
            }
        }
    }

    #[test]
    fn default_graph_marks_its_targets() {
        let graph = default_graph(1920, 1080);
        let find = |name: &str| graph.textures.iter().find(|t| t.name == name).unwrap();
        assert!(find("shadow_map").depth);
        assert!(find("scene_depth").depth);
        assert!(!find("scene_color").depth);
        assert_eq!(find("scene_msaa").samples, 4);
        assert_eq!(find("scene_color").samples, 1);
        assert!(find("bloom_a").half_res);
        assert!(find("bloom_b").half_res);
        assert!(find("bloom_result").half_res);
        // A one-pixel target has no half-resolution level.
        let tiny = default_graph(1, 1);
        assert!(
            tiny.textures
                .iter()
                .filter(|t| t.name.starts_with("bloom"))
                .all(|t| !t.half_res)
        );
        assert!(tiny.order().is_ok());
    }

    #[test]
    fn order_reports_a_cycle_by_name() {
        let mut graph = RenderGraph::new();
        graph.add_pass(GraphPass {
            name: "a".into(),
            inputs: vec!["t".into()],
            outputs: vec!["u".into()],
            kind: GraphPassKind::Scene,
        });
        graph.add_pass(GraphPass {
            name: "b".into(),
            inputs: vec!["u".into()],
            outputs: vec!["v".into()],
            kind: GraphPassKind::Post,
        });
        graph.add_pass(GraphPass {
            name: "c".into(),
            inputs: vec!["v".into()],
            outputs: vec!["t".into()],
            kind: GraphPassKind::Overlay,
        });
        let err = graph.order().expect_err("a b c a is a cycle");
        assert_eq!(err, vec!["a".to_string(), "b".to_string(), "c".to_string()]);

        // A two-pass cycle names both passes.
        let mut pair = RenderGraph::new();
        pair.add_pass(GraphPass {
            name: "x".into(),
            inputs: vec!["y".into()],
            outputs: vec!["z".into()],
            kind: GraphPassKind::Scene,
        });
        pair.add_pass(GraphPass {
            name: "y".into(),
            inputs: vec!["z".into()],
            outputs: vec!["y".into()],
            kind: GraphPassKind::Post,
        });
        assert_eq!(
            pair.order().unwrap_err(),
            vec!["x".to_string(), "y".to_string()]
        );

        // An acyclic graph orders every pass exactly once.
        let mut chain = RenderGraph::new();
        chain.add_pass(GraphPass {
            name: "first".into(),
            inputs: vec![],
            outputs: vec!["mid".into()],
            kind: GraphPassKind::Shadow,
        });
        chain.add_pass(GraphPass {
            name: "second".into(),
            inputs: vec!["mid".into()],
            outputs: vec!["last".into()],
            kind: GraphPassKind::Post,
        });
        assert_eq!(chain.order().unwrap(), vec![0, 1]);
        // An empty graph orders nothing and errors on nothing.
        assert_eq!(RenderGraph::new().order().unwrap(), Vec::<usize>::new());
    }

    #[test]
    fn pass_io_reports_what_a_pass_touches() {
        let graph = default_graph(800, 600);
        let scene = graph.passes.iter().position(|p| p.name == "scene").unwrap();
        let (inputs, outputs) = graph.pass_io(scene);
        assert_eq!(inputs, vec!["shadow_map".to_string()]);
        assert_eq!(
            outputs,
            vec![
                "scene_msaa".to_string(),
                "scene_depth".to_string(),
                "scene_color".to_string()
            ]
        );
        // An index past the end reads and writes nothing.
        assert_eq!(graph.pass_io(999), (Vec::new(), Vec::new()));
    }

    #[test]
    fn parallelism_needs_disjoint_textures() {
        let graph = default_graph(800, 600);
        let index = |name: &str| graph.passes.iter().position(|p| p.name == name).unwrap();
        let shadow = index("shadow");
        let sky = index("sky");
        let scene = index("scene");
        let cluster = index("cluster");
        let overlay = index("overlay");

        // Shadow and sky touch nothing in common.
        assert!(graph.can_parallel(shadow, sky));
        // The scene reads the shadow map, so it cannot run beside it.
        assert!(!graph.can_parallel(shadow, scene));
        assert!(!graph.can_parallel(scene, shadow));
        // The cluster pass reads the depth the scene writes.
        assert!(!graph.can_parallel(scene, cluster));
        // The overlay reads the swapchain the composite writes.
        let composite = index("post_composite");
        assert!(!graph.can_parallel(composite, overlay));
        // A pass is never parallel with itself.
        assert!(!graph.can_parallel(scene, scene));
        // An index past the end never runs in parallel.
        assert!(!graph.can_parallel(scene, 999));

        // Two passes that only read the same texture can run together.
        let mut graph = RenderGraph::new();
        graph.add_pass(GraphPass {
            name: "read_a".into(),
            inputs: vec!["shared".into()],
            outputs: vec![],
            kind: GraphPassKind::Post,
        });
        graph.add_pass(GraphPass {
            name: "read_b".into(),
            inputs: vec!["shared".into()],
            outputs: vec![],
            kind: GraphPassKind::Overlay,
        });
        graph.add_pass(GraphPass {
            name: "writer".into(),
            inputs: vec![],
            outputs: vec!["shared".into()],
            kind: GraphPassKind::Scene,
        });
        assert!(graph.can_parallel(0, 1));
        assert!(!graph.can_parallel(0, 2));
        assert!(!graph.can_parallel(1, 2));
    }
}
