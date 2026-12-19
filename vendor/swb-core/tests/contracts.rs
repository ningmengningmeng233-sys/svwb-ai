//! Contract tests for Task 1 extensions:
//! 1. LiveSpec (earth_sigil_count, clue_count, entered->cooperation, faiths,
//!    followers_evolved_this_match, destroyed_followers, destroyed_amulets, phase="mulligan")
//! 2. Mulligan search when `mulligan_keep_cost < 0`
//! 3. `datagen::generate_v3` with obs_v3 (1024B) + oracle (256B) + Mulligan samples
//! 4. `ArchPosterior::expected_remaining`

use std::collections::HashMap;
use std::sync::Arc;

use swb_core::bundle::load_bundle;
use swb_core::obs::{
    encode_v3, OBS_OFF_COOPERATION, OBS_OFF_EARTH_SIGILS, OBS_OFF_EVOLVED_MATCH, OBS_OFF_PHASE,
    OBS_V3_SIZE, ORACLE_OBS_SIZE,
};
use swb_core::search::arena::{GameSpec, Side};
use swb_core::search::datagen::generate_v3;
use swb_core::search::determinize::{ArchEntry, ArchPosterior, Belief};
use swb_core::search::eval::{Heuristic, Weights};
use swb_core::search::live::{build, view, LiveAmulet, LiveBoard, LiveFaith, LiveSide, LiveSpec};
use swb_core::search::teacher::{analyze, TeacherCfg};
use swb_core::state::Phase;

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data");

fn ensure_bundle() {
    let _ = load_bundle(&format!("{DATA}/bundle.json")).unwrap();
}

#[test]
fn live_spec_extended_fields_and_mulligan_roundtrip() {
    ensure_bundle();
    let spec = LiveSpec {
        seed: 7,
        turn: Some(5),
        first: 0,
        phase: Some("main".to_string()),
        me: LiveSide {
            class_id: 3,
            hp: 18,
            pp: 5,
            max_pp: 5,
            evo: 2,
            super_evo: 2,
            turns_started: 3,
            followers_evolved_this_match: 1,
            entered: vec![10021110, 10122110, 10121140],
            destroyed_followers: vec![10123120],
            destroyed_amulets: vec![90031210],
            faiths: vec![LiveFaith { id: 10634120, value: 4 }],
            hand: vec![10122310],
            deck: vec![10021110; 20],
            deck_list: vec![10021110; 40],
            board: vec![LiveBoard::Amulet(LiveAmulet {
                card: 90031210,
                countdown: None,
                activated: false,
                earth_sigil_count: 3,
                clue_count: 2,
            })],
            ..Default::default()
        },
        opp: LiveSide {
            class_id: 2,
            hp: 20,
            pp: 0,
            max_pp: 4,
            turns_started: 2,
            hand_hidden: 4,
            deck_count: 30,
            ..Default::default()
        },
    };
    let env = build(&spec).expect("live build main");
    let mut obs = vec![0u8; OBS_V3_SIZE];
    encode_v3(&env.core, 0, &mut obs);
    assert_eq!(obs[OBS_OFF_PHASE], 1);
    assert_eq!(obs[OBS_OFF_COOPERATION], 3);
    assert_eq!(obs[OBS_OFF_EARTH_SIGILS], 3);
    assert_eq!(obs[OBS_OFF_EVOLVED_MATCH], 1);
    assert_eq!(obs[290], 1);
    assert_eq!(obs[292], 4);
    assert_eq!(obs[104 + 2], 2);
    assert_eq!(obs[104 + 11], 3);

    let v = view(&env, 0, 7);
    assert_eq!(v.phase.as_deref(), Some("main"));
    assert_eq!(v.me.followers_evolved_this_match, 1);
    assert_eq!(v.me.destroyed_followers, vec![10123120]);
    assert_eq!(v.me.destroyed_amulets, vec![90031210]);
    assert_eq!(v.me.faiths, vec![LiveFaith { id: 10634120, value: 4 }]);
    match &v.me.board[0] {
        LiveBoard::Amulet(a) => {
            assert_eq!(a.earth_sigil_count, 3);
            assert_eq!(a.clue_count, 2);
        }
        other => panic!("expected amulet, got {other:?}"),
    }

    let mut mull_spec = spec.clone();
    mull_spec.turn = Some(0);
    mull_spec.phase = Some("mulligan".to_string());
    mull_spec.me.hand = vec![10021110, 10122110, 10124110, 10123140];
    mull_spec.me.turns_started = 0;
    mull_spec.me.board.clear();
    mull_spec.me.faiths.clear();
    let mut gm = build(&mull_spec).expect("live build mulligan");
    assert_eq!(gm.core.state.phase, Phase::Mulligan);
    assert_eq!(gm.core.state.mulligan_completed, [false, false]);
    let mut cfg = TeacherCfg::default();
    cfg.worlds = 2;
    cfg.reply = false;
    cfg.mulligan_keep_cost = -1;
    let ev = Heuristic { w: Weights::default() };
    let an = analyze(&mut gm, &cfg, &Belief::Oracle, &ev, 99);
    assert!(!an.trivial);
    assert_eq!(an.q.len(), 16);
}

#[test]
fn arch_posterior_expected_remaining_and_datagen_v3() {
    ensure_bundle();
    let b = swb_core::bundle::bundle();
    let c_a = b.card(10021110).unwrap();
    let c_b = b.card(10122110).unwrap();
    let e_a = ArchEntry {
        counts: [(10021110, 40)].into_iter().collect(),
        cards: vec![(c_a, 40)],
        log_prior: 0.0,
        filler: vec![],
    };
    let e_b = ArchEntry {
        counts: [(10122110, 40)].into_iter().collect(),
        cards: vec![(c_b, 40)],
        log_prior: 0.0,
        filler: vec![],
    };
    let post = ArchPosterior::new(vec![e_a, e_b], 0.05);
    let rev: HashMap<i64, u32> = [(10021110, 2)].into_iter().collect();
    let probs = post.posterior(&rev);
    assert!(probs[0] > 0.95 && (probs.iter().sum::<f64>() - 1.0).abs() < 1e-6);
    let rem = post.expected_remaining(&rev);
    assert!(*rem.get(&10021110).unwrap() > 35.0);

    let spec = GameSpec {
        deck_a: vec![10021110; 40],
        class_a: 2,
        deck_b: vec![10171110; 40],
        class_b: 7,
        seed: 7,
        first: 0,
    };
    let mut cfg = TeacherCfg::default();
    cfg.worlds = 2;
    cfg.plan.beam = 6;
    cfg.reply = false;
    cfg.mulligan_keep_cost = -1;
    let side = Side {
        cfg,
        belief: Arc::new(Belief::Oracle),
        ev: Arc::new(Heuristic { w: Weights::default() }),
    };
    let batch = generate_v3(&[spec], &[&side], 1, 7);
    let n = batch.len();
    assert!(n > 0);
    assert_eq!(batch.obs_v3.len(), n * OBS_V3_SIZE);
    assert_eq!(batch.oracle.len(), n * ORACLE_OBS_SIZE);
    let has_mulligan = (0..n).any(|i| batch.obs_v3[i * OBS_V3_SIZE + OBS_OFF_PHASE] == 0);
    assert!(has_mulligan, "generate_v3 should record Mulligan samples when mulligan_keep_cost < 0");
}
