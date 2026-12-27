use bevy::{
    input::mouse::MouseWheel, prelude::*, transform::TransformSystems, window::PrimaryWindow,
};

use crate::{
    AppState, SimParams,
    sectarii::{Brain, Neat, Sectarian},
    world::{torus_delta, wrap_pos},
};

pub struct CameraPlugin;

impl Plugin for CameraPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(UiInputGuard::default()).add_systems(
            PostUpdate,
            camera_control_system.before(TransformSystems::Propagate),
        );
    }
}

#[derive(Component)]
pub struct MainCamera;

#[derive(Resource, Default)]
pub struct UiInputGuard {
    pub pointer_over_ui: bool,
    pub keyboard_over_ui: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CameraMode {
    Free,
    FollowBest,
    FollowSelected,
}

#[derive(Resource)]
pub struct CameraController {
    pub mode: CameraMode,
    pub pos: Vec2,
    pub vel: Vec2,
    pub scale: f32,
    pub target_scale: f32,
    pub scale_vel: f32,
    pub anchor_pos: Vec2,
    pub anchor_vel: Vec2,
    pub leash_offset: Vec2,
    pub leash_vel: Vec2,
    pub followed_best: Option<Entity>,
    pub best_hold_secs: f32,
    pub drag_active: bool,
    pub drag_moved_px: f32,
    pub last_cursor: Option<Vec2>,
}

impl Default for CameraController {
    fn default() -> Self {
        Self {
            mode: CameraMode::Free,
            pos: Vec2::ZERO,
            vel: Vec2::ZERO,
            scale: 2.2,
            target_scale: 2.2,
            scale_vel: 0.0,
            anchor_pos: Vec2::ZERO,
            anchor_vel: Vec2::ZERO,
            leash_offset: Vec2::ZERO,
            leash_vel: Vec2::ZERO,
            followed_best: None,
            best_hold_secs: 0.0,
            drag_active: false,
            drag_moved_px: 0.0,
            last_cursor: None,
        }
    }
}

impl CameraController {
    pub fn reset_for_new_world(&mut self) {
        self.pos = Vec2::ZERO;
        self.vel = Vec2::ZERO;
        self.scale = 2.4;
        self.target_scale = 2.4;
        self.scale_vel = 0.0;
        self.anchor_pos = Vec2::ZERO;
        self.anchor_vel = Vec2::ZERO;
        self.leash_offset = Vec2::ZERO;
        self.leash_vel = Vec2::ZERO;
        self.followed_best = None;
        self.best_hold_secs = 0.0;
    }

    pub fn recenter_leash(&mut self) {
        self.leash_offset = Vec2::ZERO;
        self.leash_vel = Vec2::ZERO;
    }

    pub fn focus_world_point(&mut self, world_pos: Vec2, world_half_size: f32) {
        self.anchor_pos = self.pos;
        self.leash_offset = Vec2::ZERO;
        self.leash_vel = Vec2::ZERO;
        if self.mode == CameraMode::Free {
            self.vel = torus_delta(self.pos, world_pos, world_half_size) * 4.5;
        }
    }
}

/// Shared selection state read by both `camera` and `ui`.
#[derive(Resource, Default)]
pub struct SelectionState {
    pub selected_entity: Option<Entity>,
    pub selected_key: Option<usize>,
    pub hovered_entity: Option<Entity>,
}

#[allow(clippy::too_many_arguments)]
fn camera_control_system(
    state: Res<State<AppState>>,
    time: Res<Time<Real>>,
    params: Res<SimParams>,
    guard: Res<UiInputGuard>,
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    mut wheel_reader: MessageReader<MouseWheel>,
    window_q: Query<&Window, With<PrimaryWindow>>,
    neat: Res<Neat>,
    mut ctrl: ResMut<CameraController>,
    mut sel: ResMut<SelectionState>,
    sectarii: Query<(Entity, &Transform, &Brain), (With<Sectarian>, Without<MainCamera>)>,
    mut cam_q: Query<(&mut Transform, &mut Projection), With<MainCamera>>,
) {
    let dt = time.delta_secs().clamp(0.0001, 0.05);
    let Ok((mut cam_tf, mut proj)) = cam_q.single_mut() else {
        return;
    };

    if *state.get() == AppState::StartMenu {
        // Gentle scenic drift while viewing the StartMenu backdrop
        let t = time.elapsed_secs() * 0.12;
        ctrl.pos = Vec2::new(t.cos() * 420.0, t.sin() * 260.0);
        cam_tf.translation.x = ctrl.pos.x;
        cam_tf.translation.y = ctrl.pos.y;
        if let Projection::Orthographic(ref mut ortho) = *proj {
            ortho.scale = 3.2;
        }
        return;
    }

    // 1. Zooming works smoothly in ALL modes (Free, FollowBest, FollowSelected)
    if !guard.pointer_over_ui {
        for ev in wheel_reader.read() {
            let zoom_factor = if ev.y > 0.0 {
                0.86
            } else if ev.y < 0.0 {
                1.16
            } else {
                1.0
            };
            ctrl.target_scale = (ctrl.target_scale * zoom_factor).clamp(0.16, 24.0);
        }
    } else {
        wheel_reader.clear();
    }

    if !guard.keyboard_over_ui {
        if keys.pressed(KeyCode::Equal) || keys.pressed(KeyCode::NumpadAdd) {
            ctrl.target_scale = (ctrl.target_scale * (1.0 - 1.8 * dt)).clamp(0.16, 24.0);
        }
        if keys.pressed(KeyCode::Minus) || keys.pressed(KeyCode::NumpadSubtract) {
            ctrl.target_scale = (ctrl.target_scale * (1.0 + 1.8 * dt)).clamp(0.16, 24.0);
        }
        if keys.just_pressed(KeyCode::KeyC) {
            ctrl.recenter_leash();
        }
    }

    // Spring-damper zoom interpolation
    let zoom_force = (ctrl.target_scale - ctrl.scale) * 64.0 - ctrl.scale_vel * 14.0;
    ctrl.scale_vel += zoom_force * dt;
    ctrl.scale = (ctrl.scale + ctrl.scale_vel * dt).clamp(0.16, 24.0);

    // 2. Keyboard & Mouse Drag Panning (works as direct momentum in Free, or leashed offset in Follow modes)
    let mut kb_dir = Vec2::ZERO;
    if !guard.keyboard_over_ui {
        if keys.pressed(KeyCode::KeyW) || keys.pressed(KeyCode::ArrowUp) {
            kb_dir.y += 1.0;
        }
        if keys.pressed(KeyCode::KeyS) || keys.pressed(KeyCode::ArrowDown) {
            kb_dir.y -= 1.0;
        }
        if keys.pressed(KeyCode::KeyA) || keys.pressed(KeyCode::ArrowLeft) {
            kb_dir.x -= 1.0;
        }
        if keys.pressed(KeyCode::KeyD) || keys.pressed(KeyCode::ArrowRight) {
            kb_dir.x += 1.0;
        }
    }
    let kb_accel = if kb_dir != Vec2::ZERO {
        kb_dir.normalize() * (2400.0 * ctrl.scale)
    } else {
        Vec2::ZERO
    };

    let mut drag_impulse = Vec2::ZERO;
    let cursor_pos = window_q.single().ok().and_then(|w| w.cursor_position());
    let drag_pressed = mouse.pressed(MouseButton::Left) || mouse.pressed(MouseButton::Middle);

    if (mouse.just_pressed(MouseButton::Left) || mouse.just_pressed(MouseButton::Middle))
        && !guard.pointer_over_ui
    {
        ctrl.drag_active = true;
        ctrl.drag_moved_px = 0.0;
        ctrl.last_cursor = cursor_pos;
    }
    if ctrl.drag_active && drag_pressed {
        if let (Some(cur), Some(prev)) = (cursor_pos, ctrl.last_cursor) {
            let delta_px = cur - prev;
            ctrl.drag_moved_px += delta_px.length();
            // Convert screen pixel drag into world delta (Y inverted)
            let world_delta = Vec2::new(-delta_px.x, delta_px.y) * ctrl.scale;
            drag_impulse = world_delta / dt;
            ctrl.last_cursor = Some(cur);
        }
    } else if !drag_pressed {
        ctrl.drag_active = false;
        ctrl.last_cursor = None;
    }

    // 3. Mode-specific weighted dynamics (continuous toroidal wrap)
    let half = params.world_half_size;
    match ctrl.mode {
        CameraMode::Free => {
            if ctrl.drag_active && drag_impulse.length_squared() > 0.01 {
                ctrl.vel = ctrl.vel.lerp(drag_impulse, (18.0 * dt).min(1.0));
            } else {
                ctrl.vel += kb_accel * dt;
                // Heavy fluid damping gives tactile camera weight
                ctrl.vel *= (-7.0 * dt).exp();
            }
            let vel = ctrl.vel;
            ctrl.pos = wrap_pos(ctrl.pos + vel * dt, half);
            ctrl.anchor_pos = ctrl.pos;
        }
        CameraMode::FollowBest => {
            ctrl.best_hold_secs += dt;
            let cur_best = ctrl.followed_best.and_then(|e| {
                sectarii.get(e).ok().map(|(_, tr, br)| {
                    let fit = neat.0.agents.get(&br.key).map(|a| a.fitness).unwrap_or(0.0);
                    (e, tr.translation.truncate(), fit)
                })
            });

            // Switch champion only if current died or a new candidate beats it by >= 20% after 2.0s hold
            let top_candidate = sectarii
                .iter()
                .map(|(e, tr, br)| {
                    let fit = neat.0.agents.get(&br.key).map(|a| a.fitness).unwrap_or(0.0);
                    (e, tr.translation.truncate(), fit, br.key)
                })
                .max_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));

            let target_pos = match (cur_best, top_candidate) {
                (Some((ce, cpos, cfit)), Some((te, tpos, tfit, tkey))) => {
                    if ce != te && ctrl.best_hold_secs >= 2.0 && tfit > cfit * 1.20 + 0.2 {
                        ctrl.followed_best = Some(te);
                        ctrl.best_hold_secs = 0.0;
                        sel.selected_entity = Some(te);
                        sel.selected_key = Some(tkey);
                        tpos
                    } else {
                        cpos
                    }
                }
                (None, Some((te, tpos, _, tkey))) => {
                    ctrl.followed_best = Some(te);
                    ctrl.best_hold_secs = 0.0;
                    sel.selected_entity = Some(te);
                    sel.selected_key = Some(tkey);
                    tpos
                }
                (Some((_, cpos, _)), None) => cpos,
                (None, None) => ctrl.anchor_pos,
            };

            update_leashed_follow(&mut ctrl, target_pos, kb_accel, drag_impulse, dt, half);
        }
        CameraMode::FollowSelected => {
            // If selected entity dies, stay smoothly at its last anchor_pos (zero sudden jump)
            let target_pos = sel
                .selected_entity
                .and_then(|e| sectarii.get(e).ok())
                .map(|(_, tr, _)| tr.translation.truncate())
                .unwrap_or(ctrl.anchor_pos);

            update_leashed_follow(&mut ctrl, target_pos, kb_accel, drag_impulse, dt, half);
        }
    }

    cam_tf.translation.x = ctrl.pos.x;
    cam_tf.translation.y = ctrl.pos.y;
    if let Projection::Orthographic(ref mut ortho) = *proj {
        ortho.scale = ctrl.scale;
    }
}

fn update_leashed_follow(
    ctrl: &mut CameraController,
    target_pos: Vec2,
    kb_accel: Vec2,
    drag_impulse: Vec2,
    dt: f32,
    half: f32,
) {
    // 1. Capped spring-damper moves anchor_pos along shortest toroidal vector (no seam slingshot)
    let disp = torus_delta(ctrl.anchor_pos, target_pos, half);
    let spring = disp * 18.0 - ctrl.anchor_vel * 7.5;
    ctrl.anchor_vel += spring * dt;
    let max_speed = 2600.0 * ctrl.scale.max(0.75);
    if ctrl.anchor_vel.length() > max_speed {
        ctrl.anchor_vel = ctrl.anchor_vel.normalize() * max_speed;
    }
    ctrl.anchor_pos += ctrl.anchor_vel * dt;
    let wrapped_anchor = wrap_pos(ctrl.anchor_pos, half);
    let shift = wrapped_anchor - ctrl.anchor_pos;
    if shift != Vec2::ZERO {
        ctrl.anchor_pos = wrapped_anchor;
        ctrl.pos += shift;
    }

    // 2. Leash offset lets user pan freely around the tracked individual up to a soft leash radius
    let max_leash = 560.0 * ctrl.scale.max(0.5);
    if ctrl.drag_active && drag_impulse.length_squared() > 0.01 {
        ctrl.leash_vel = ctrl.leash_vel.lerp(drag_impulse, (18.0 * dt).min(1.0));
    } else {
        ctrl.leash_vel += kb_accel * dt;
        // Soft elastic pull if pushed beyond 75% of leash radius
        let leash_len = ctrl.leash_offset.length();
        if leash_len > max_leash * 0.75 {
            let excess = leash_len - max_leash * 0.75;
            let pull = -ctrl.leash_offset.normalize_or_zero() * excess * 8.0;
            ctrl.leash_vel += pull * dt;
        }
        ctrl.leash_vel *= (-7.5 * dt).exp();
    }
    ctrl.leash_offset += ctrl.leash_vel * dt;
    if ctrl.leash_offset.length() > max_leash {
        ctrl.leash_offset = ctrl.leash_offset.normalize() * max_leash;
    }

    // 3. Final camera position combines smoothed anchor + leashed offset with light weight
    let desired = ctrl.anchor_pos + ctrl.leash_offset;
    let cam_spring = torus_delta(ctrl.pos, desired, half) * 42.0 - ctrl.vel * 11.0;
    ctrl.vel += cam_spring * dt;
    ctrl.pos = wrap_pos(ctrl.pos + ctrl.vel * dt, half);
}
