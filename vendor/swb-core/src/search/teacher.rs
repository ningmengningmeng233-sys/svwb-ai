//! PIMC teacher over determinized worlds, built on turn-macro planning.
//!
//! Per decision, for each of `worlds` determinizations (in parallel):
//! 1. exact lethal search (`find_lethal`);
//! 2. beam plan of the rest of the decider's turn -> leaves per first action;
//! 3. opponent reply: for the best leaf of each promising first action, the
//!    opponent plans their whole next turn in the same world (with their
//!    sampled hand and deck) and the result is scored for the decider.
//! The first action with the best mean value across worlds is played; the
//! teacher re-plans at every decision, so information revealed mid-turn is
//! used immediately.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[cfg(not(target_arch = "wasm32"))]
pub type ThreadPool = rayon::ThreadPool;
#[cfg(target_arch = "wasm32")]
#[derive(Clone, Debug)]
pub struct ThreadPool;

use crate::env::*;
use crate::state::Phase;

use super::determinize::{determinize_counted, Belief};
use super::eval::{terminal_value, Evaluator};
use super::plan::{find_lethal, legal, plan_many, PlanCfg, Stats};
use super::rng::Rng;

#[derive(Clone, Debug)]
pub struct TeacherCfg {
    pub worlds: usize,
    pub plan: PlanCfg,
    pub reply: bool,
    pub reply_plan: PlanCfg,
    /// First actions (ranked by own-turn value) that get an opponent reply.
    pub reply_firsts: usize,
    /// Leaves per first action that get a reply (best own-turn values first).
    pub reply_per_first: usize,
    /// Upper bound on opponent-reply searches per world.
    pub reply_cap: usize,
    pub lethal_budget: usize,
    pub threads: usize,
    pub mulligan_keep_cost: i64,
    /// Cards whose rules could add face damage (lethal-search pruning);
    /// `None` disables pruning.
    pub burst: Option<Arc<HashSet<i64>>>,
    /// Resident worker pool (`threads` > 1); `None` runs on the caller.
    pub pool: Option<Arc<ThreadPool>>,
    /// Replay the chosen line while the game stays deterministic.
    pub reuse_lines: bool,
    /// Root policy prior: expand only the `prior_k` most likely first actions
    /// under `Evaluator::policy` (plus END_TURN); 0 expands everything.
    pub prior_k: usize,
    /// Weight of the opponent-reply value against the own-turn leaf value
    /// (1.0 = trust the opponent's best reply fully, the original).
    pub reply_weight: f32,
}

impl Default for TeacherCfg {
    fn default() -> Self {
        TeacherCfg {
            worlds: 6,
            plan: PlanCfg::default(),
            reply: true,
            reply_plan: PlanCfg { beam: 6, per_root: 1, max_depth: 30, node_cap: 4_000, root_only: None, leaf_top: 0, leaf_by_first: false, step_prior_k: 0 },
            reply_firsts: 6,
            reply_per_first: 3,
            reply_cap: 14,
            lethal_budget: 3_000,
            threads: 1,
            mulligan_keep_cost: 3,
            burst: None,
            pool: None,
            reuse_lines: true,
            prior_k: 0,
            reply_weight: 1.0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Analysis {
    pub action: u16,
    /// Mean value per legal first action (decider's perspective).
    pub q: Vec<(u16, f32)>,
    pub lethal_worlds: usize,
    pub worlds: usize,
    pub stats: Stats,
    pub micros: u64,
    pub trivial: bool,
    /// Own-turn action sequence for the chosen action (first element), from
    /// the world that valued it most; callers may replay its tail while the
    /// game stays deterministic.
    pub line: Vec<u16>,
    /// Every world has a proven lethal for the chosen line.
    pub all_lethal: bool,
    /// Number of determinized worlds that fell back to `Belief::Oracle`.
    pub belief_fallbacks: u64,
    /// True when every determinized world produced an empty action-value map.
    pub degraded: bool,
}

/// Replays the tail of the last chosen line while the game stays
/// deterministic: the engine RNG was not consumed, no card was drawn by the
/// decider and the opponent's hand size is unchanged since the line was
/// chosen. Anything else (or an illegal next step) drops the line.
#[derive(Default, Clone)]
pub struct LineCache {
    key: Option<(i64, i64, i64)>,
    snap: (u64, usize, usize),
    line: std::collections::VecDeque<u16>,
    pub reused: u64,
}

impl LineCache {
    fn snap(env: &Env, me: i64) -> (u64, usize, usize) {
        (env.core.rng.digest(), env.core.p(me).deck.len(), env.core.p(1 - me).hand.len())
    }
    fn key(env: &Env) -> (i64, i64, i64) {
        (env.core.turn(), env.core.state.active_player, env.decision_player())
    }
    pub fn take(&mut self, env: &mut Env) -> Option<u16> {
        let me = env.decision_player();
        if self.key != Some(Self::key(env)) || self.snap != Self::snap(env, me) || self.line.is_empty() {
            self.line.clear();
            return None;
        }
        let next = *self.line.front()?;
        if !legal(env).contains(&next) {
            self.line.clear();
            return None;
        }
        self.line.pop_front();
        self.reused += 1;
        self.snap = Self::snap(env, me);
        Some(next)
    }
    /// Remember `line[1..]` after choosing `line[0]` in `env` (before stepping).
    pub fn store(&mut self, env: &Env, line: &[u16], action: u16) {
        self.line.clear();
        if line.first() == Some(&action) {
            self.line.extend(line[1..].iter().copied());
        }
        self.key = Some(Self::key(env));
        self.snap = Self::snap(env, env.decision_player());
    }
}

/// The longest prefix of the chosen action's per-world lines on which at
/// least two thirds of the worlds agree. Following a single world's line
/// tailors later moves to that world's (sampled) opponent hand; the
/// consensus prefix only contains moves that are good across worlds.
fn consensus_line(results: &[WorldResult], action: u16) -> Vec<u16> {
    let lines: Vec<&Vec<u16>> = results.iter().filter_map(|r| r.lines.get(&action)).collect();
    let mut prefix = vec![action];
    if lines.is_empty() {
        return prefix;
    }
    let need = (2 * results.len() + 2) / 3;
    loop {
        let k = prefix.len();
        let mut counts: HashMap<u16, usize> = HashMap::new();
        for l in &lines {
            if l.len() > k && l[..k] == prefix[..] {
                *counts.entry(l[k]).or_default() += 1;
            }
        }
        match counts.into_iter().max_by_key(|&(a, n)| (n, std::cmp::Reverse(a))) {
            Some((a, n)) if n >= need => prefix.push(a),
            _ => break,
        }
    }
    prefix
}

#[cfg(not(target_arch = "wasm32"))]
pub fn make_pool(threads: usize) -> Option<Arc<ThreadPool>> {
    if threads <= 1 {
        return None;
    }
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().ok().map(Arc::new)
}

#[cfg(target_arch = "wasm32")]
pub fn make_pool(_threads: usize) -> Option<Arc<ThreadPool>> {
    None
}

fn mulligan_curve_bonus(hand: &[crate::state::HandCard]) -> f32 {
    let mut score = 0.0f32;
    let mut has_early = false;
    let mut has_three = false;
    for c in hand {
        let cost = c.current_cost();
        if cost <= 2 {
            has_early = true;
            score += 0.012;
        } else if cost == 3 {
            has_three = true;
            score += 0.006;
        } else if cost >= 6 {
            score -= 0.010;
        }
    }
    if has_early {
        score += 0.01;
    }
    if has_three {
        score += 0.005;
    }
    score.clamp(-0.05, 0.05)
}

fn analyze_mulligan(
    env: &Env,
    acts: &[u16],
    cfg: &TeacherCfg,
    belief: &Belief,
    ev: &dyn Evaluator,
    seed: u64,
) -> Analysis {
    #[cfg(not(target_arch = "wasm32"))]
    let started = Instant::now();
    let me = env.decision_player();
    let worlds = if matches!(belief, Belief::Cheat) { 1 } else { cfg.worlds.max(1) };
    let mut seeder = Rng::new(seed);
    let seeds: Vec<u64> = (0..worlds).map(|_| seeder.next_u64()).collect();
    let mut children: Vec<(u16, Env)> = Vec::with_capacity(worlds * acts.len());
    let mut errors = 0u64;
    let mut belief_fallbacks = 0u64;
    for &s in &seeds {
        let (world, fb) = determinize_counted(env, me, belief, &mut Rng::new(s));
        belief_fallbacks += u64::from(fb);
        for &a in acts {
            let mut child = world.clone();
            if child.step(a as usize).is_err() {
                errors += 1;
                continue;
            }
            if !child.core.terminated() && child.core.state.phase == Phase::Mulligan {
                let opp_acts = legal(&mut child);
                if !opp_acts.is_empty() {
                    let opp_a = mulligan_action(&mut child, 3, &opp_acts);
                    let _ = child.step(opp_a as usize);
                }
            }
            if !child.core.terminated()
                && child.core.state.phase == Phase::Main
                && child.core.state.active_player != me
                && legal(&mut child).contains(&(END_TURN as u16))
            {
                let _ = child.step(END_TURN);
            }
            children.push((a, child));
        }
    }
    let items: Vec<(&crate::engine::Engine, i64)> = children.iter().map(|(_, c)| (&c.core, me)).collect();
    let mut vals = vec![0.0f32; items.len()];
    if !items.is_empty() {
        ev.eval_leaves(&items, &mut vals);
    }
    let (mut min_v, mut max_v) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in &vals {
        if v.is_finite() {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    let flat = !min_v.is_finite() || (max_v - min_v).abs() < 1e-6;
    let mut sum: HashMap<u16, (f32, usize)> = HashMap::new();
    for ((a, child), v) in children.iter().zip(vals.iter()) {
        let mut score = if v.is_finite() { *v } else { 0.0 };
        if flat {
            score += mulligan_curve_bonus(&child.core.p(me).hand);
        }
        let e = sum.entry(*a).or_insert((0.0, 0));
        e.0 += score;
        e.1 += 1;
    }
    let mut q: Vec<(u16, f32)> = acts
        .iter()
        .filter_map(|&a| sum.get(&a).map(|&(s, n)| (a, s / n as f32)))
        .collect();
    q.sort_by_key(|(a, _)| *a);
    let best = q.iter().cloned().fold(None, |m: Option<(u16, f32)>, x| match m {
        Some(b) if b.1 >= x.1 => Some(b),
        _ => Some(x),
    });
    let action = best.map_or(acts[0], |b| b.0);
    let mut out = Analysis {
        action,
        q,
        lethal_worlds: 0,
        worlds,
        stats: Stats {
            expanded: children.len() as u64,
            evaluated: items.len() as u64,
            eval_calls: usize::from(!items.is_empty()) as u64,
            leaves: items.len() as u64,
            errors,
            lethal_nodes: 0,
            lethal_skipped: 0,
        },
        micros: 0,
        trivial: false,
        line: vec![action],
        all_lethal: false,
        belief_fallbacks,
        degraded: children.is_empty() && !acts.is_empty(),
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        out.micros = started.elapsed().as_micros() as u64;
    }
    out
}

fn mulligan_action(env: &mut Env, keep_cost: i64, acts: &[u16]) -> u16 {
    let dp = env.decision_player();
    let hand = &env.core.p(dp).hand;
    let n = env.core.cfg.starting_hand.min(hand.len());
    let mut mask = 0usize;
    for (i, c) in hand.iter().take(n).enumerate() {
        if c.definition.cost > keep_cost {
            mask |= 1 << i;
        }
    }
    let a = (CHOICE_OFFSET + mask) as u16;
    if acts.contains(&a) { a } else { acts[0] }
}

struct WorldResult {
    q: HashMap<u16, f32>,
    lethal: bool,
    /// Best own-turn line per first action.
    lines: HashMap<u16, Vec<u16>>,
}

#[cfg(not(target_arch = "wasm32"))]
fn par_map<T: Sync, R: Send>(items: &[T], pool: Option<&ThreadPool>, f: impl Fn(&T) -> R + Sync + Send) -> Vec<R> {
    match pool {
        Some(pool) if items.len() > 1 => pool.install(|| items.par_iter().map(&f).collect()),
        _ => items.iter().map(&f).collect(),
    }
}

#[cfg(target_arch = "wasm32")]
fn par_map<T: Sync, R: Send>(items: &[T], _pool: Option<&ThreadPool>, f: impl Fn(&T) -> R + Sync + Send) -> Vec<R> {
    items.iter().map(&f).collect()
}

/// All worlds advance together: one lockstep beam search over every world,
/// then one lockstep batch of opponent-reply searches over every candidate
/// leaf of every world. Each beam level is a single evaluator call.
fn worlds_values(root: &Env, me: i64, cfg: &TeacherCfg, belief: &Belief, ev: &dyn Evaluator, seeds: &[u64], forbidden: &HashSet<u64>, stats: &mut Stats, belief_fallbacks: &mut u64) -> Vec<WorldResult> {
    let win = ev.win_value();
    let mut worlds: Vec<Env> = Vec::with_capacity(seeds.len());
    for &s in seeds {
        let (w, fb) = determinize_counted(root, me, belief, &mut Rng::new(s));
        *belief_fallbacks += u64::from(fb);
        worlds.push(w);
    }
    let pool = cfg.pool.as_deref();
    let burst = cfg.burst.as_deref();
    let lethal: Vec<(Option<Vec<u16>>, Stats)> = par_map(&worlds, pool, |w| {
        let mut st = Stats::default();
        (find_lethal(w, me, cfg.lethal_budget, burst, &mut st), st)
    });
    for (_, st) in &lethal {
        stats.add(st);
    }
    // Skip the turn search only if every world has a proven lethal; otherwise
    // every world is searched so all actions share one denominator.
    let all_lethal = lethal.iter().all(|(l, _)| l.is_some());
    let open: Vec<usize> = (0..worlds.len()).filter(|&w| !all_lethal || lethal[w].0.is_none()).collect();
    let roots: Vec<(&Env, i64)> = open.iter().map(|&w| (&worlds[w], me)).collect();
    let mut planned = if roots.is_empty() { vec![] } else { plan_many(&roots, ev, &cfg.plan, pool, forbidden, stats) };
    if !forbidden.is_empty() && !planned.is_empty() && planned.iter().all(|l| l.is_empty()) {
        planned = plan_many(&roots, ev, &cfg.plan, pool, &HashSet::new(), stats);
    }
    let mut leaves: Vec<Vec<super::plan::Leaf>> = (0..worlds.len()).map(|_| vec![]).collect();
    for (k, ls) in open.iter().zip(planned) {
        leaves[*k] = ls;
    }
    struct Ranked {
        by_first: HashMap<u16, Vec<usize>>,
        ranked: Vec<(u16, f32)>,
    }
    let mut ranks = vec![];
    // Reply candidates: (world, first action, leaf index).
    let mut cands: Vec<(usize, u16, usize)> = vec![];
    for (w, ls) in leaves.iter().enumerate() {
        let mut by_first: HashMap<u16, Vec<usize>> = HashMap::new();
        for (i, l) in ls.iter().enumerate() {
            by_first.entry(l.first).or_default().push(i);
        }
        for v in by_first.values_mut() {
            v.sort_by(|&a, &b| ls[b].value.partial_cmp(&ls[a].value).unwrap_or(std::cmp::Ordering::Equal));
        }
        let mut ranked: Vec<(u16, f32)> = by_first.iter().map(|(&a, v)| (a, ls[v[0]].value)).collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
        if cfg.reply {
            let mut budget = cfg.reply_cap;
            // Round-robin over first actions so every promising one gets replies.
            'outer: for round in 0..cfg.reply_per_first {
                for &(a, _) in ranked.iter().take(cfg.reply_firsts) {
                    if budget == 0 {
                        break 'outer;
                    }
                    if let Some(&i) = by_first[&a].get(round) {
                        budget -= 1;
                        cands.push((w, a, i));
                    }
                }
            }
        }
        ranks.push(Ranked { by_first, ranked });
    }
    let opp = 1 - me;
    // Leaves that need an opponent search (non-terminal, opponent to act).
    let needs: Vec<usize> = (0..cands.len())
        .filter(|&k| {
            let (w, _, i) = cands[k];
            let e = &leaves[w][i].env;
            !e.core.terminated() && !e.truncated && e.decision_player() == opp
        })
        .collect();
    let reply_roots: Vec<(&Env, i64)> = needs.iter().map(|&k| (&leaves[cands[k].0][cands[k].2].env, opp)).collect();
    let replies = if reply_roots.is_empty() { vec![] } else { plan_many(&reply_roots, ev, &cfg.reply_plan, pool, &HashSet::new(), stats) };
    let mut reply_of: HashMap<usize, f32> = HashMap::new();
    for (j, &k) in needs.iter().enumerate() {
        // The opponent maximizes its own value; zero-sum for the decider.
        if let Some(best) = replies[j].iter().map(|r| r.value).fold(None, |m: Option<f32>, x| Some(m.map_or(x, |m| m.max(x)))) {
            reply_of.insert(k, -best);
        }
    }
    let mut out = vec![];
    for (w, r) in ranks.iter().enumerate() {
        let ls = &leaves[w];
        if all_lethal {
            let seq = lethal[w].0.as_ref().expect("all worlds lethal");
            let q: HashMap<u16, f32> = [(seq[0], win)].into_iter().collect();
            let lines: HashMap<u16, Vec<u16>> = [(seq[0], seq.clone())].into_iter().collect();
            out.push(WorldResult { q, lethal: true, lines });
            continue;
        }
        let mut lines: HashMap<u16, Vec<u16>> = r.by_first.iter().map(|(&a, v)| (a, ls[v[0]].seq.clone())).collect();
        let mut q: HashMap<u16, f32> = r.ranked.iter().cloned().collect();
        if cfg.reply {
            let mut drops = vec![];
            let mut replied: HashMap<u16, f32> = HashMap::new();
            for (k, &(cw, a, i)) in cands.iter().enumerate() {
                if cw != w {
                    continue;
                }
                let leaf = &ls[i];
                let rv = terminal_value(&leaf.env.core, me, win).unwrap_or_else(|| {
                    let r = *reply_of.get(&k).unwrap_or(&leaf.value);
                    cfg.reply_weight * r + (1.0 - cfg.reply_weight) * leaf.value
                });
                drops.push(leaf.value - rv);
                let e = replied.entry(a).or_insert(f32::NEG_INFINITY);
                if rv > *e {
                    *e = rv;
                    // Keep the line whose opponent-reply value is best.
                    lines.insert(a, leaf.seq.clone());
                }
            }
            let mean_drop = if drops.is_empty() { 0.0 } else { (drops.iter().sum::<f32>() / drops.len() as f32).max(0.0) };
            for &(a, v) in &r.ranked {
                q.insert(a, *replied.get(&a).unwrap_or(&(v - mean_drop)));
            }
        }
        if let Some(seq) = &lethal[w].0 {
            q.insert(seq[0], win);
            lines.insert(seq[0], seq.clone());
        }
        out.push(WorldResult { q, lethal: lethal[w].0.is_some(), lines });
    }
    out
}

pub fn analyze(env: &mut Env, cfg: &TeacherCfg, belief: &Belief, ev: &dyn Evaluator, seed: u64) -> Analysis {
    analyze_with(env, cfg, belief, ev, seed, &HashSet::new())
}

/// `visited`: public keys of positions already passed through this turn.
/// Top-`k` legal first actions under the evaluator's policy head, END_TURN
/// always kept. `None` when there is no prior or nothing to narrow.
fn prior_keep(env: &Env, k: usize, ev: &dyn Evaluator, acts: &[u16]) -> Option<HashSet<u16>> {
    if k == 0 || acts.len() <= k {
        return None;
    }
    let lg = ev.policy(&env.core, env.decision_player())?;
    let mut ranked = acts.to_vec();
    ranked.sort_by(|&a, &b| lg[b as usize].partial_cmp(&lg[a as usize]).unwrap_or(std::cmp::Ordering::Equal));
    let mut keep: HashSet<u16> = ranked.into_iter().take(k).collect();
    if acts.contains(&(END_TURN as u16)) {
        keep.insert(END_TURN as u16);
    }
    Some(keep)
}

pub fn analyze_with(env: &mut Env, cfg: &TeacherCfg, belief: &Belief, ev: &dyn Evaluator, seed: u64, visited: &HashSet<u64>) -> Analysis {
    #[cfg(not(target_arch = "wasm32"))]
    let started = Instant::now();
    let acts = legal(env);
    let mut out = Analysis::default();
    if acts.is_empty() {
        return out;
    }
    if acts.len() == 1 {
        out.action = acts[0];
        out.trivial = true;
        return out;
    }
    if env.core.state.phase == Phase::Mulligan {
        if cfg.mulligan_keep_cost < 0 {
            return analyze_mulligan(env, &acts, cfg, belief, ev, seed);
        }
        out.action = mulligan_action(env, cfg.mulligan_keep_cost, &acts);
        out.trivial = true;
        return out;
    }
    let me = env.decision_player();
    let narrowed;
    let cfg = match prior_keep(env, cfg.prior_k, ev, &acts) {
        Some(keep) => {
            let mut c = cfg.clone();
            c.plan.root_only = Some(Arc::new(keep));
            narrowed = c;
            &narrowed
        }
        None => cfg,
    };
    let worlds = if matches!(belief, Belief::Cheat) { 1 } else { cfg.worlds.max(1) };
    let mut seeder = Rng::new(seed);
    let seeds: Vec<u64> = (0..worlds).map(|_| seeder.next_u64()).collect();
    let root: &Env = env;
    let mut stats = Stats::default();
    let mut belief_fallbacks = 0u64;
    let results = worlds_values(root, me, cfg, belief, ev, &seeds, visited, &mut stats, &mut belief_fallbacks);
    out.stats = stats;
    out.belief_fallbacks = belief_fallbacks;
    let (q, action, lethal_worlds, all_lethal, degraded) = aggregate_world_q(&results, &acts, ev.win_value());
    out.lethal_worlds = lethal_worlds;
    out.all_lethal = all_lethal;
    out.degraded = degraded;
    out.action = action;
    out.q = q;
    out.worlds = worlds;
    out.line = consensus_line(&results, out.action);
    #[cfg(not(target_arch = "wasm32"))]
    {
        out.micros = started.elapsed().as_micros() as u64;
    }
    #[cfg(target_arch = "wasm32")]
    {
        out.micros = 0;
    }
    out
}

fn aggregate_world_q(results: &[WorldResult], acts: &[u16], win: f32) -> (Vec<(u16, f32)>, u16, usize, bool, bool) {
    // Mean over all non-empty worlds. An action a world did not value counts as
    // that world's worst value; when every world has a proven lethal, as a loss,
    // so the most widely proven lethal first action wins. Empty `q` worlds are
    // skipped so they never pollute the floor with `+inf`.
    let every_world_has_lethal = !results.is_empty() && results.iter().all(|r| r.lethal);
    let mut valid_worlds = 0usize;
    let mut sum: HashMap<u16, (f32, usize)> = HashMap::new();
    for r in results {
        if !every_world_has_lethal && r.q.is_empty() {
            continue;
        }
        let floor = if every_world_has_lethal {
            -win
        } else {
            r.q.values().copied().filter(|v| v.is_finite()).fold(f32::INFINITY, f32::min)
        };
        if !floor.is_finite() {
            continue;
        }
        valid_worlds += 1;
        for &a in acts {
            let raw_v = *r.q.get(&a).unwrap_or(&floor);
            let v = if raw_v.is_finite() { raw_v } else { floor };
            let e = sum.entry(a).or_insert((0.0, 0));
            e.0 += v;
            e.1 += 1;
        }
    }
    if valid_worlds == 0 {
        let q: Vec<(u16, f32)> = acts.iter().map(|&a| (a, 0.0)).collect();
        let fallback_action = acts
            .iter()
            .copied()
            .find(|&a| a != END_TURN as u16)
            .unwrap_or_else(|| acts.first().copied().unwrap_or(END_TURN as u16));
        return (q, fallback_action, 0, false, true);
    }
    // Actions every valid world pruned (they return to a visited position) only
    // count if nothing else is left.
    let seen_any: HashSet<u16> = results.iter().flat_map(|r| r.q.keys().copied()).collect();
    let mut q: Vec<(u16, f32)> = acts
        .iter()
        .filter(|a| seen_any.is_empty() || seen_any.contains(a))
        .map(|a| {
            let mean = sum
                .get(a)
                .filter(|(_, n)| *n > 0)
                .map_or(0.0, |(s, n)| s / *n as f32);
            (*a, mean)
        })
        .collect();
    q.sort_by_key(|(a, _)| *a);
    let best = q.iter().cloned().fold(None, |m: Option<(u16, f32)>, x| match m {
        Some(b) if b.1 >= x.1 => Some(b),
        _ => Some(x),
    });
    let action = best.map_or(acts[0], |b| b.0);
    // Count lethal worlds strictly for the chosen first action: each world must
    // prove lethal AND value `action` at win (>= win - 1e-3). Incompatible lethal
    // first actions across worlds must never report `all_lethal = true`.
    let lethal_worlds = results
        .iter()
        .filter(|r| {
            r.lethal
                && r.q
                    .get(&action)
                    .is_some_and(|&v| v.is_finite() && v >= win - 1e-3)
        })
        .count();
    let all_lethal = !results.is_empty() && lethal_worlds == results.len();
    (q, action, lethal_worlds, all_lethal, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::load_bundle;
    use crate::env::deck_from_ids;
    use crate::search::determinize::{ArchEntry, ArchPosterior};
    use crate::search::eval::{Heuristic, Weights};

    #[test]
    fn empty_world_q_does_not_pollute_with_infinity_or_force_end_turn() {
        let acts = vec![END_TURN as u16, 1u16, 2u16];
        let empty_world = WorldResult {
            q: HashMap::new(),
            lethal: false,
            lines: HashMap::new(),
        };
        let mut good_q = HashMap::new();
        good_q.insert(END_TURN as u16, -0.2);
        good_q.insert(1u16, 0.1);
        good_q.insert(2u16, 0.45);
        let good_world = WorldResult {
            q: good_q,
            lethal: false,
            lines: HashMap::new(),
        };

        let (q, best_act, lethal_w, all_lethal, degraded) =
            aggregate_world_q(&[empty_world, good_world], &acts, 1.0);
        assert!(!degraded);
        assert!(!all_lethal);
        assert_eq!(lethal_w, 0);
        assert_eq!(best_act, 2u16, "empty world must not poison q to +inf and pick END_TURN");
        for &(_, v) in &q {
            assert!(v.is_finite(), "aggregated q must stay finite, got {v}");
        }
        let q_map: HashMap<u16, f32> = q.into_iter().collect();
        assert!((q_map[&2u16] - 0.45).abs() < 1e-6);
    }

    #[test]
    fn all_empty_worlds_marks_degraded_with_finite_q() {
        let acts = vec![END_TURN as u16, 3u16];
        let empty1 = WorldResult { q: HashMap::new(), lethal: false, lines: HashMap::new() };
        let empty2 = WorldResult { q: HashMap::new(), lethal: false, lines: HashMap::new() };
        let (q, best_act, _, all_lethal, degraded) =
            aggregate_world_q(&[empty1, empty2], &acts, 1.0);
        assert!(degraded);
        assert!(!all_lethal);
        assert_eq!(best_act, 3u16);
        assert!(q.iter().all(|&(_, v)| v.is_finite() && v == 0.0));
    }

    #[test]
    fn incompatible_world_lethals_do_not_set_all_lethal() {
        let acts = vec![END_TURN as u16, 1u16, 2u16];
        let mut q1 = HashMap::new();
        q1.insert(1u16, 1.0);
        let mut l1 = HashMap::new();
        l1.insert(1u16, vec![1u16, 10u16]);
        let w1 = WorldResult { q: q1, lethal: true, lines: l1 };

        let mut q2 = HashMap::new();
        q2.insert(2u16, 1.0);
        let mut l2 = HashMap::new();
        l2.insert(2u16, vec![2u16, 11u16]);
        let w2 = WorldResult { q: q2, lethal: true, lines: l2 };

        let (_q, best_act, lethal_w, all_lethal, degraded) =
            aggregate_world_q(&[w1, w2], &acts, 1.0);
        assert!(!degraded);
        assert!(best_act == 1u16 || best_act == 2u16);
        assert_eq!(lethal_w, 1, "only 1 world is lethal for the chosen action");
        assert!(!all_lethal, "incompatible lethal first actions must not set all_lethal=true");

        // When both worlds prove lethal on the same chosen action, all_lethal must be true.
        let mut qs1 = HashMap::new();
        qs1.insert(1u16, 1.0);
        let mut qs2 = HashMap::new();
        qs2.insert(1u16, 1.0);
        let ws1 = WorldResult { q: qs1, lethal: true, lines: HashMap::from([(1u16, vec![1u16])]) };
        let ws2 = WorldResult { q: qs2, lethal: true, lines: HashMap::from([(1u16, vec![1u16])]) };
        let (_q2, best_act2, lethal_w2, all_lethal2, degraded2) =
            aggregate_world_q(&[ws1, ws2], &acts, 1.0);
        assert!(!degraded2);
        assert_eq!(best_act2, 1u16);
        assert_eq!(lethal_w2, 2);
        assert!(all_lethal2);
    }

    #[test]
    fn analyze_tracks_belief_fallbacks_when_arch_class_missing() {
        let data = concat!(env!("CARGO_MANIFEST_DIR"), "/data/bundle.json");
        let b = load_bundle(data).unwrap();
        let c1: Vec<i64> = b
            .cards
            .iter()
            .filter(|c| c.is_collectible && (c.class_id == 1 || c.class_id == 0))
            .take(14)
            .flat_map(|c| [c.card_id; 3])
            .take(40)
            .collect();
        let c2: Vec<i64> = b
            .cards
            .iter()
            .filter(|c| c.is_collectible && (c.class_id == 2 || c.class_id == 0))
            .take(14)
            .flat_map(|c| [c.card_id; 3])
            .take(40)
            .collect();
        let d1 = deck_from_ids(&c1).unwrap();
        let d2 = deck_from_ids(&c2).unwrap();
        let mut env = Env::new(d1, 1, d2.clone(), 2, 101);
        env.reset(101).unwrap();
        // Advance past mulligan so `analyze` runs main-phase search across worlds.
        let m0 = legal(&mut env)[0];
        env.step(m0 as usize).unwrap();
        let m1 = legal(&mut env)[0];
        env.step(m1 as usize).unwrap();
        while !env.core.terminated() && legal(&mut env).len() <= 1 {
            let a = legal(&mut env)[0];
            env.step(a as usize).unwrap();
        }

        let opp_cls = env.core.player_classes[(1 - env.decision_player()) as usize];
        let opp_cards: &[crate::bundle::Card] = if opp_cls == 2 {
            d2.as_slice()
        } else {
            &env.core.deck_lists[(1 - env.decision_player()) as usize]
        };
        let mut counts = HashMap::new();
        for c in opp_cards {
            *counts.entry(c.card_id).or_default() += 1;
        }
        let cards_vec: Vec<_> = counts
            .iter()
            .map(|(&cid, &n)| (b.card(cid).unwrap(), n))
            .collect();
        let post = ArchPosterior::new(
            vec![ArchEntry { counts, cards: cards_vec, log_prior: 0.0, filler: vec![] }],
            0.05,
        );

        let mut cfg = TeacherCfg::default();
        cfg.worlds = 3;
        cfg.plan.beam = 4;
        cfg.reply = false;
        let ev = Heuristic { w: Weights::default() };

        // Missing opponent class in Arch belief -> increments belief_fallbacks.
        let mut wrong_arch = HashMap::new();
        wrong_arch.insert(if opp_cls == 7 { 6 } else { 7 }, post.clone());
        let an_miss = analyze(&mut env, &cfg, &Belief::Arch(wrong_arch), &ev, 777);
        assert_eq!(an_miss.belief_fallbacks, 3);

        // Matching opponent class -> belief_fallbacks == 0.
        let mut right_arch = HashMap::new();
        right_arch.insert(opp_cls, post);
        let an_hit = analyze(&mut env, &cfg, &Belief::Arch(right_arch), &ev, 777);
        assert_eq!(an_hit.belief_fallbacks, 0);
    }
}
