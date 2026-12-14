//! Stack-based bytecode backtracking execution engine for TokensRegex.
//!
//! Avoids unbounded call-stack recursion, guards against zero-width repetition loops,
//! and enforces `max_steps` with [`StanzaError::QueryExec`] (`E502`).

// DD:DQ-175 — Executes TokensRegex over regular syntactic words with zero-width loop prevention and max_steps E502 guard.

use stanza_resf_infra::{Result, StanzaError};

use crate::attr::{SentenceView, WordView};

use super::parser::{AttrOp, AttrPred, GroupMeta, NodeExpr, NumericCmp, SeqExpr, SpecialPred};

const ENGINE_NAME: &str = "tokensregex";

/// Compiled linear bytecode program for a [`super::TokensRegexPattern`].
#[derive(Debug, Clone)]
pub(crate) struct Program {
    insts: Vec<Inst>,
    groups: Vec<GroupMeta>,
}

#[derive(Debug, Clone)]
enum Inst {
    Token(NodeExpr),
    StartAnchor,
    EndAnchor,
    Split {
        primary: usize,
        secondary: usize,
    },
    Jump(usize),
    GroupStart(usize),
    GroupEnd(usize),
    /// Pushes current token position to detect zero-width loop iterations.
    LoopEnter(usize),
    /// Fails the current branch if the loop iteration consumed zero tokens.
    LoopCheckProgress(usize),
    /// Requires every sub-program to match the exact same `[start, end)` span.
    AndPrograms(Vec<Program>),
    Match,
}

#[derive(Debug, Clone)]
pub(crate) struct RawMatch {
    pub(crate) begin: usize,
    pub(crate) end: usize,
    /// Captured group ranges indexed by 1-based group id (`slots[group_id - 1]`).
    pub(crate) group_ranges: Vec<Option<(usize, usize)>>,
}

#[derive(Debug, Clone)]
struct Frame {
    pc: usize,
    pos: usize,
    /// Open start offsets for each capturing group (`0..groups.len()`).
    group_starts: Vec<Option<usize>>,
    /// Completed `(begin, end)` spans for each capturing group (`0..groups.len()`).
    group_spans: Vec<Option<(usize, usize)>>,
    /// Saved entry token positions for active repetition loops to prevent zero-width cycles.
    loop_marks: Vec<(usize, usize)>,
}

impl Program {
    pub(crate) fn compile(expr: &SeqExpr, groups: Vec<GroupMeta>) -> Self {
        let mut compiler = Compiler {
            insts: Vec::new(),
            next_loop_id: 0,
            total_groups: groups.len(),
        };
        compiler.emit(expr);
        compiler.insts.push(Inst::Match);
        Self {
            insts: compiler.insts,
            groups,
        }
    }

    pub(crate) fn groups(&self) -> &[GroupMeta] {
        &self.groups
    }

    /// Attempts to match this program starting at `start_pos`.
    ///
    /// When `require_end` is `true`, only matches ending at `view.regular_len()` succeed.
    pub(crate) fn match_at(
        &self,
        view: &SentenceView<'_>,
        start_pos: usize,
        require_end: bool,
        max_steps: usize,
    ) -> Result<Option<RawMatch>> {
        let mut steps = 0usize;
        self.match_at_with_budget(view, start_pos, require_end, None, &mut steps, max_steps)
    }

    fn match_at_with_budget(
        &self,
        view: &SentenceView<'_>,
        start_pos: usize,
        require_end: bool,
        exact_end: Option<usize>,
        steps: &mut usize,
        max_steps: usize,
    ) -> Result<Option<RawMatch>> {
        let num_groups = self.groups.len();
        let initial = Frame {
            pc: 0,
            pos: start_pos,
            group_starts: vec![None; num_groups],
            group_spans: vec![None; num_groups],
            loop_marks: Vec::new(),
        };
        let mut stack = vec![initial];
        let words = view.regular_words();

        while let Some(mut frame) = stack.pop() {
            *steps += 1;
            if *steps > max_steps {
                return Err(StanzaError::query_exec(
                    ENGINE_NAME,
                    format!(
                        "backtracking step limit ({max_steps}) exceeded; simplify nested quantifiers or raise TokensRegexOptions::max_steps"
                    ),
                ));
            }

            let Some(inst) = self.insts.get(frame.pc) else {
                continue;
            };

            match inst {
                Inst::Match => {
                    if require_end && frame.pos != words.len() {
                        continue;
                    }
                    if let Some(target_end) = exact_end
                        && frame.pos != target_end
                    {
                        continue;
                    }
                    return Ok(Some(RawMatch {
                        begin: start_pos,
                        end: frame.pos,
                        group_ranges: frame.group_spans,
                    }));
                }
                Inst::StartAnchor => {
                    if frame.pos == 0 {
                        frame.pc += 1;
                        stack.push(frame);
                    }
                }
                Inst::EndAnchor => {
                    if frame.pos == words.len() {
                        frame.pc += 1;
                        stack.push(frame);
                    }
                }
                Inst::Token(node_expr) => {
                    if let Some(word_view) = words.get(frame.pos)
                        && eval_node(node_expr, word_view)
                    {
                        frame.pos += 1;
                        frame.pc += 1;
                        stack.push(frame);
                    }
                }
                Inst::Jump(target) => {
                    frame.pc = *target;
                    stack.push(frame);
                }
                Inst::Split { primary, secondary } => {
                    // Push secondary first so primary is popped and explored first (LIFO).
                    let mut alt = frame.clone();
                    alt.pc = *secondary;
                    stack.push(alt);

                    frame.pc = *primary;
                    stack.push(frame);
                }
                Inst::GroupStart(group_idx) => {
                    if let Some(slot) = frame.group_starts.get_mut(*group_idx) {
                        *slot = Some(frame.pos);
                    }
                    frame.pc += 1;
                    stack.push(frame);
                }
                Inst::GroupEnd(group_idx) => {
                    if let Some(start) = frame.group_starts.get(*group_idx).copied().flatten()
                        && let Some(span_slot) = frame.group_spans.get_mut(*group_idx)
                    {
                        *span_slot = Some((start, frame.pos));
                    }
                    frame.pc += 1;
                    stack.push(frame);
                }
                Inst::LoopEnter(loop_id) => {
                    frame.loop_marks.push((*loop_id, frame.pos));
                    frame.pc += 1;
                    stack.push(frame);
                }
                Inst::LoopCheckProgress(loop_id) => {
                    let entered_pos = pop_loop_mark(&mut frame.loop_marks, *loop_id);
                    if entered_pos != Some(frame.pos) {
                        frame.pc += 1;
                        stack.push(frame);
                    }
                }
                Inst::AndPrograms(sub_programs) => {
                    if let Some(first_prog) = sub_programs.first() {
                        // Collect candidate end positions for the first conjunct; for each,
                        // verify all remaining conjuncts match the exact same span.
                        let candidates = first_prog
                            .collect_matches_at_with_budget(view, frame.pos, steps, max_steps)?;
                        // Push in reverse so the earliest-priority candidate is explored first.
                        for cand in candidates.into_iter().rev() {
                            let mut all_ok = true;
                            let mut merged_spans = frame.group_spans.clone();
                            merge_group_spans(&mut merged_spans, &cand.group_ranges);

                            for other in &sub_programs[1..] {
                                match other.match_at_with_budget(
                                    view,
                                    frame.pos,
                                    false,
                                    Some(cand.end),
                                    steps,
                                    max_steps,
                                )? {
                                    Some(other_match) => {
                                        merge_group_spans(
                                            &mut merged_spans,
                                            &other_match.group_ranges,
                                        );
                                    }
                                    None => {
                                        all_ok = false;
                                        break;
                                    }
                                }
                            }
                            if all_ok {
                                let mut next_frame = frame.clone();
                                next_frame.pos = cand.end;
                                next_frame.group_spans = merged_spans;
                                next_frame.pc += 1;
                                stack.push(next_frame);
                            }
                        }
                    } else {
                        frame.pc += 1;
                        stack.push(frame);
                    }
                }
            }
        }

        Ok(None)
    }

    fn collect_matches_at_with_budget(
        &self,
        view: &SentenceView<'_>,
        start_pos: usize,
        steps: &mut usize,
        max_steps: usize,
    ) -> Result<Vec<RawMatch>> {
        let num_groups = self.groups.len();
        let initial = Frame {
            pc: 0,
            pos: start_pos,
            group_starts: vec![None; num_groups],
            group_spans: vec![None; num_groups],
            loop_marks: Vec::new(),
        };
        let mut stack = vec![initial];
        let words = view.regular_words();
        let mut results = Vec::new();

        while let Some(mut frame) = stack.pop() {
            *steps += 1;
            if *steps > max_steps {
                return Err(StanzaError::query_exec(
                    ENGINE_NAME,
                    format!(
                        "backtracking step limit ({max_steps}) exceeded; simplify nested quantifiers or raise TokensRegexOptions::max_steps"
                    ),
                ));
            }

            let Some(inst) = self.insts.get(frame.pc) else {
                continue;
            };

            match inst {
                Inst::Match => {
                    results.push(RawMatch {
                        begin: start_pos,
                        end: frame.pos,
                        group_ranges: frame.group_spans,
                    });
                }
                Inst::StartAnchor => {
                    if frame.pos == 0 {
                        frame.pc += 1;
                        stack.push(frame);
                    }
                }
                Inst::EndAnchor => {
                    if frame.pos == words.len() {
                        frame.pc += 1;
                        stack.push(frame);
                    }
                }
                Inst::Token(node_expr) => {
                    if let Some(word_view) = words.get(frame.pos)
                        && eval_node(node_expr, word_view)
                    {
                        frame.pos += 1;
                        frame.pc += 1;
                        stack.push(frame);
                    }
                }
                Inst::Jump(target) => {
                    frame.pc = *target;
                    stack.push(frame);
                }
                Inst::Split { primary, secondary } => {
                    let mut alt = frame.clone();
                    alt.pc = *secondary;
                    stack.push(alt);

                    frame.pc = *primary;
                    stack.push(frame);
                }
                Inst::GroupStart(group_idx) => {
                    if let Some(slot) = frame.group_starts.get_mut(*group_idx) {
                        *slot = Some(frame.pos);
                    }
                    frame.pc += 1;
                    stack.push(frame);
                }
                Inst::GroupEnd(group_idx) => {
                    if let Some(start) = frame.group_starts.get(*group_idx).copied().flatten()
                        && let Some(span_slot) = frame.group_spans.get_mut(*group_idx)
                    {
                        *span_slot = Some((start, frame.pos));
                    }
                    frame.pc += 1;
                    stack.push(frame);
                }
                Inst::LoopEnter(loop_id) => {
                    frame.loop_marks.push((*loop_id, frame.pos));
                    frame.pc += 1;
                    stack.push(frame);
                }
                Inst::LoopCheckProgress(loop_id) => {
                    let entered_pos = pop_loop_mark(&mut frame.loop_marks, *loop_id);
                    if entered_pos != Some(frame.pos) {
                        frame.pc += 1;
                        stack.push(frame);
                    }
                }
                Inst::AndPrograms(sub_programs) => {
                    if let Some(first_prog) = sub_programs.first() {
                        let candidates = first_prog
                            .collect_matches_at_with_budget(view, frame.pos, steps, max_steps)?;
                        for cand in candidates.into_iter().rev() {
                            let mut all_ok = true;
                            let mut merged_spans = frame.group_spans.clone();
                            merge_group_spans(&mut merged_spans, &cand.group_ranges);
                            for other in &sub_programs[1..] {
                                match other.match_at_with_budget(
                                    view,
                                    frame.pos,
                                    false,
                                    Some(cand.end),
                                    steps,
                                    max_steps,
                                )? {
                                    Some(other_match) => {
                                        merge_group_spans(
                                            &mut merged_spans,
                                            &other_match.group_ranges,
                                        );
                                    }
                                    None => {
                                        all_ok = false;
                                        break;
                                    }
                                }
                            }
                            if all_ok {
                                let mut next_frame = frame.clone();
                                next_frame.pos = cand.end;
                                next_frame.group_spans = merged_spans;
                                next_frame.pc += 1;
                                stack.push(next_frame);
                            }
                        }
                    } else {
                        frame.pc += 1;
                        stack.push(frame);
                    }
                }
            }
        }

        Ok(results)
    }
}

fn pop_loop_mark(marks: &mut Vec<(usize, usize)>, target_id: usize) -> Option<usize> {
    while let Some((id, pos)) = marks.pop() {
        if id == target_id {
            return Some(pos);
        }
    }
    None
}

fn merge_group_spans(dest: &mut [Option<(usize, usize)>], src: &[Option<(usize, usize)>]) {
    for (d, s) in dest.iter_mut().zip(src.iter()) {
        if s.is_some() {
            *d = *s;
        }
    }
}

struct Compiler {
    insts: Vec<Inst>,
    next_loop_id: usize,
    total_groups: usize,
}

impl Compiler {
    fn emit(&mut self, expr: &SeqExpr) {
        match expr {
            SeqExpr::Token(node) => self.insts.push(Inst::Token(node.clone())),
            SeqExpr::StartAnchor => self.insts.push(Inst::StartAnchor),
            SeqExpr::EndAnchor => self.insts.push(Inst::EndAnchor),
            SeqExpr::Concat(items) => {
                for item in items {
                    self.emit(item);
                }
            }
            SeqExpr::Group { group_id, inner } => {
                if let Some(gid) = group_id {
                    let slot = gid.saturating_sub(1);
                    self.insts.push(Inst::GroupStart(slot));
                    self.emit(inner);
                    self.insts.push(Inst::GroupEnd(slot));
                } else {
                    self.emit(inner);
                }
            }
            SeqExpr::Or(branches) => {
                if branches.is_empty() {
                    return;
                }
                let mut jump_to_end = Vec::with_capacity(branches.len());
                for (idx, branch) in branches.iter().enumerate() {
                    let is_last = idx + 1 == branches.len();
                    if is_last {
                        self.emit(branch);
                    } else {
                        let split_pc = self.insts.len();
                        self.insts.push(Inst::Split {
                            primary: split_pc + 1,
                            secondary: 0,
                        });
                        self.emit(branch);
                        let jmp_pc = self.insts.len();
                        self.insts.push(Inst::Jump(0));
                        jump_to_end.push(jmp_pc);
                        let next_branch_pc = self.insts.len();
                        self.insts[split_pc] = Inst::Split {
                            primary: split_pc + 1,
                            secondary: next_branch_pc,
                        };
                    }
                }
                let end_pc = self.insts.len();
                for jmp_pc in jump_to_end {
                    self.insts[jmp_pc] = Inst::Jump(end_pc);
                }
            }
            SeqExpr::And(branches) => {
                let placeholder_groups: Vec<GroupMeta> = (1..=self.total_groups)
                    .map(|idx| GroupMeta {
                        index: idx,
                        name: None,
                    })
                    .collect();
                let mut sub_programs = Vec::with_capacity(branches.len());
                for branch in branches {
                    sub_programs.push(Program::compile(branch, placeholder_groups.clone()));
                }
                self.insts.push(Inst::AndPrograms(sub_programs));
            }
            SeqExpr::Repeat {
                inner,
                min,
                max,
                greedy,
            } => {
                // Emit `min` mandatory copies.
                for _ in 0..*min {
                    self.emit(inner);
                }
                match max {
                    Some(max_val) => {
                        let extra = max_val.saturating_sub(*min);
                        for _ in 0..extra {
                            let split_pc = self.insts.len();
                            self.insts.push(Inst::Split {
                                primary: 0,
                                secondary: 0,
                            });
                            let body_pc = self.insts.len();
                            let loop_id = self.alloc_loop_id();
                            self.insts.push(Inst::LoopEnter(loop_id));
                            self.emit(inner);
                            self.insts.push(Inst::LoopCheckProgress(loop_id));
                            let after_pc = self.insts.len();
                            let (primary, secondary) = if *greedy {
                                (body_pc, after_pc)
                            } else {
                                (after_pc, body_pc)
                            };
                            self.insts[split_pc] = Inst::Split { primary, secondary };
                        }
                    }
                    None => {
                        let split_pc = self.insts.len();
                        self.insts.push(Inst::Split {
                            primary: 0,
                            secondary: 0,
                        });
                        let body_pc = self.insts.len();
                        let loop_id = self.alloc_loop_id();
                        self.insts.push(Inst::LoopEnter(loop_id));
                        self.emit(inner);
                        self.insts.push(Inst::LoopCheckProgress(loop_id));
                        self.insts.push(Inst::Jump(split_pc));
                        let after_pc = self.insts.len();
                        let (primary, secondary) = if *greedy {
                            (body_pc, after_pc)
                        } else {
                            (after_pc, body_pc)
                        };
                        self.insts[split_pc] = Inst::Split { primary, secondary };
                    }
                }
            }
        }
    }

    fn alloc_loop_id(&mut self) -> usize {
        let id = self.next_loop_id;
        self.next_loop_id += 1;
        id
    }
}

fn eval_node(expr: &NodeExpr, word: &WordView<'_>) -> bool {
    match expr {
        NodeExpr::Any => true,
        NodeExpr::Attr(pred) => eval_attr(pred, word),
        NodeExpr::Not(inner) => !eval_node(inner, word),
        NodeExpr::And(items) => items.iter().all(|item| eval_node(item, word)),
        NodeExpr::Or(items) => items.iter().any(|item| eval_node(item, word)),
    }
}

fn eval_attr(pred: &AttrPred, word: &WordView<'_>) -> bool {
    let val = word.attr(&pred.key);
    match &pred.op {
        AttrOp::Match(matcher) => val.as_deref().is_some_and(|s| matcher.is_match(s)),
        AttrOp::Special(special) => match special {
            SpecialPred::IsNil => val.is_none(),
            SpecialPred::Exists => val.is_some(),
            SpecialPred::IsNum => val
                .as_deref()
                .is_some_and(|s| s.parse::<f64>().is_ok_and(f64::is_finite)),
        },
        AttrOp::Numeric { cmp, value } => {
            let Some(raw) = val.as_deref() else {
                return false;
            };
            let Ok(parsed) = raw.parse::<f64>() else {
                return false;
            };
            if !parsed.is_finite() {
                return false;
            }
            match cmp {
                NumericCmp::Lt => parsed < *value,
                NumericCmp::Le => parsed <= *value,
                NumericCmp::Gt => parsed > *value,
                NumericCmp::Ge => parsed >= *value,
                NumericCmp::Eq => (parsed - *value).abs() == 0.0,
                NumericCmp::Ne => (parsed - *value).abs() != 0.0,
            }
        }
    }
}
