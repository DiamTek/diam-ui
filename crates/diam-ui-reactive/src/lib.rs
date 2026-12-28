// diam-ui
// Copyright (C) 2026 DiamTek / Alexéy Shishkin
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as
// published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program.  If not, see [https://www.gnu.org/licenses/](https://www.gnu.org/licenses/).

//! Zero-dependency `#![no_std]` fine-grained reactive engine for `diam-ui`.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod reconcile;

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::any::{Any, TypeId};
use core::cell::RefCell;
use core::marker::PhantomData;

use diam_ui_core::DiamUiError;

pub use reconcile::{KeyedItem, Show, reconcile_keyed};

/// Hard maximum number of reactive flush passes before breaking a cycle (`DUI-E204`).
pub const MAX_FLUSH_PASSES: usize = 64;

/// Copy handle to a reactive ownership scope inside a [`Runtime`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ScopeId(usize);

/// Copy handle to a reactive read/write signal inside a [`Runtime`].
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Signal<T> {
    id: usize,
    _marker: PhantomData<T>,
}

impl<T> Clone for Signal<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Signal<T> {}

impl<T> Signal<T> {
    /// Returns a read-only view of this signal.
    #[must_use]
    pub const fn read_only(self) -> ReadSignal<T> {
        ReadSignal {
            id: self.id,
            _marker: PhantomData,
        }
    }
}

/// Copy read-only handle to a reactive signal inside a [`Runtime`].
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct ReadSignal<T> {
    id: usize,
    _marker: PhantomData<T>,
}

impl<T> Clone for ReadSignal<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for ReadSignal<T> {}

/// Copy handle to a memoized derived computation inside a [`Runtime`].
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Memo<T> {
    id: usize,
    _marker: PhantomData<T>,
}

impl<T> Clone for Memo<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Memo<T> {}

/// Copy handle to a reactive side-effect inside a [`Runtime`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EffectId(usize);

struct SignalNode {
    value: Box<dyn Any>,
    subscribers: Vec<Subscriber>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Subscriber {
    Memo(usize),
    Effect(usize),
}

type MemoComputeFn = Box<dyn FnMut(&mut Runtime) -> (Box<dyn Any>, bool)>;

struct MemoNode {
    value: Option<Box<dyn Any>>,
    compute: MemoComputeFn,
    deps: Vec<usize>,
    subscribers: Vec<Subscriber>,
    depth: usize,
    dirty: bool,
}

struct EffectNode {
    run: Box<dyn FnMut(&mut Runtime)>,
    deps: Vec<usize>,
    depth: usize,
    dirty: bool,
    alive: bool,
}

struct ScopeNode {
    parent: Option<ScopeId>,
    children: Vec<ScopeId>,
    cleanups: Vec<Box<dyn FnOnce()>>,
    contexts: Vec<(TypeId, Box<dyn Any>)>,
    effects: Vec<EffectId>,
    alive: bool,
}

/// Arena-backed reactive runtime with glitch-free topological flushing.
pub struct Runtime {
    signals: Vec<SignalNode>,
    memos: Vec<MemoNode>,
    effects: Vec<EffectNode>,
    scopes: Vec<ScopeNode>,
    tracking_stack: Vec<Subscriber>,
    pending_memos: Vec<usize>,
    pending_effects: Vec<usize>,
    flushing: bool,
}

impl Default for Runtime {
    fn default() -> Self {
        Self::new()
    }
}

impl Runtime {
    /// Creates an empty reactive runtime.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            signals: Vec::new(),
            memos: Vec::new(),
            effects: Vec::new(),
            scopes: Vec::new(),
            tracking_stack: Vec::new(),
            pending_memos: Vec::new(),
            pending_effects: Vec::new(),
            flushing: false,
        }
    }

    /// Creates a new root or child ownership scope.
    pub fn create_scope(&mut self, parent: Option<ScopeId>) -> ScopeId {
        let id = ScopeId(self.scopes.len());
        self.scopes.push(ScopeNode {
            parent,
            children: Vec::new(),
            cleanups: Vec::new(),
            contexts: Vec::new(),
            effects: Vec::new(),
            alive: true,
        });
        if let Some(parent_id) = parent
            && let Some(parent_scope) = self.scopes.get_mut(parent_id.0)
        {
            parent_scope.children.push(id);
        }
        id
    }

    /// Registers a cleanup callback to execute when `scope` is disposed.
    pub fn on_cleanup<F>(&mut self, scope: ScopeId, cleanup: F)
    where
        F: FnOnce() + 'static,
    {
        if let Some(node) = self.scopes.get_mut(scope.0)
            && node.alive
        {
            node.cleanups.push(Box::new(cleanup));
        }
    }

    /// Disposes `scope`, all descendant scopes, their effects, and executes cleanups in LIFO order.
    pub fn dispose_scope(&mut self, scope: ScopeId) {
        let Some((children, effects, cleanups)) = self.scopes.get_mut(scope.0).and_then(|node| {
            if !node.alive {
                return None;
            }
            node.alive = false;
            node.contexts.clear();
            Some((
                core::mem::take(&mut node.children),
                core::mem::take(&mut node.effects),
                core::mem::take(&mut node.cleanups),
            ))
        }) else {
            return;
        };

        for child in children.into_iter().rev() {
            self.dispose_scope(child);
        }
        for effect_id in effects {
            if let Some(effect) = self.effects.get_mut(effect_id.0) {
                effect.alive = false;
                effect.dirty = false;
            }
        }
        for cleanup in cleanups.into_iter().rev() {
            cleanup();
        }
    }

    /// Provides a typed context value on `scope`.
    pub fn provide_context<T: 'static>(&mut self, scope: ScopeId, value: T) {
        if let Some(node) = self.scopes.get_mut(scope.0)
            && node.alive
        {
            let type_id = TypeId::of::<T>();
            if let Some((_, existing)) = node.contexts.iter_mut().find(|(id, _)| *id == type_id) {
                *existing = Box::new(value);
            } else {
                node.contexts.push((type_id, Box::new(value)));
            }
        }
    }

    /// Looks up a typed context value starting at `scope` and walking up parent scopes.
    #[must_use]
    pub fn use_context<T: 'static>(&self, scope: ScopeId) -> Option<&T> {
        let type_id = TypeId::of::<T>();
        let mut cursor = Some(scope);
        while let Some(current) = cursor {
            let node = self.scopes.get(current.0)?;
            if let Some((_, val)) = node.contexts.iter().find(|(id, _)| *id == type_id) {
                return val.downcast_ref::<T>();
            }
            cursor = node.parent;
        }
        None
    }

    /// Creates a new signal holding `initial`.
    pub fn create_signal<T: 'static>(&mut self, initial: T) -> Signal<T> {
        let id = self.signals.len();
        self.signals.push(SignalNode {
            value: Box::new(initial),
            subscribers: Vec::new(),
        });
        Signal {
            id,
            _marker: PhantomData,
        }
    }

    /// Reads a cloned value from `signal`, tracking it if called inside a memo or effect.
    #[must_use]
    pub fn get<T: Clone + 'static>(&mut self, signal: Signal<T>) -> Option<T> {
        self.track_signal(signal.id);
        self.signals
            .get(signal.id)
            .and_then(|s| s.value.downcast_ref::<T>())
            .cloned()
    }

    /// Reads a cloned value from a read-only signal handle.
    #[must_use]
    pub fn get_read<T: Clone + 'static>(&mut self, signal: ReadSignal<T>) -> Option<T> {
        self.track_signal(signal.id);
        self.signals
            .get(signal.id)
            .and_then(|s| s.value.downcast_ref::<T>())
            .cloned()
    }

    /// Updates `signal` to `value`, scheduling downstream memos and effects.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::InvalidHandle`] if `signal` is invalid, or
    /// [`DiamUiError::ReactiveCycle`] (`DUI-E204`) if flushing exceeds [`MAX_FLUSH_PASSES`].
    pub fn set<T: 'static>(&mut self, signal: Signal<T>, value: T) -> Result<(), DiamUiError> {
        let subs = {
            let node = self
                .signals
                .get_mut(signal.id)
                .ok_or(DiamUiError::InvalidHandle)?;
            node.value = Box::new(value);
            node.subscribers.clone()
        };
        for sub in subs {
            self.mark_subscriber_dirty(sub);
        }
        if !self.flushing {
            self.flush()?;
        }
        Ok(())
    }

    /// Creates a memoized derived value that recomputes in topological order.
    pub fn create_memo<T, F>(&mut self, mut compute: F) -> Memo<T>
    where
        T: PartialEq + Clone + 'static,
        F: FnMut(&mut Self) -> T + 'static,
    {
        let id = self.memos.len();
        let boxed: MemoComputeFn = {
            let prev: RefCell<Option<T>> = RefCell::new(None);
            Box::new(move |rt| {
                let next = compute(rt);
                let changed = prev.borrow().as_ref() != Some(&next);
                *prev.borrow_mut() = Some(next.clone());
                (Box::new(next), changed)
            })
        };

        self.memos.push(MemoNode {
            value: None,
            compute: boxed,
            deps: Vec::new(),
            subscribers: Vec::new(),
            depth: 1,
            dirty: true,
        });
        let _ = self.eval_memo(id);
        Memo {
            id,
            _marker: PhantomData,
        }
    }

    /// Reads the current cached value of a [`Memo`], tracking it as a dependency.
    #[must_use]
    pub fn get_memo<T: Clone + 'static>(&mut self, memo: Memo<T>) -> Option<T> {
        if let Some(active) = self.tracking_stack.last().copied() {
            let memo_depth = self.memos.get(memo.id).map_or(1, |m| m.depth);
            if let Some(m) = self.memos.get_mut(memo.id)
                && !m.subscribers.contains(&active)
            {
                m.subscribers.push(active);
            }
            match active {
                Subscriber::Memo(mid) => {
                    if let Some(m) = self.memos.get_mut(mid) {
                        m.depth = m.depth.max(memo_depth.saturating_add(1));
                    }
                }
                Subscriber::Effect(eid) => {
                    if let Some(e) = self.effects.get_mut(eid) {
                        e.depth = e.depth.max(memo_depth.saturating_add(1));
                    }
                }
            }
        }
        self.memos
            .get(memo.id)
            .and_then(|m| m.value.as_ref())
            .and_then(|v| v.downcast_ref::<T>())
            .cloned()
    }

    /// Registers an automatically tracked effect owned by `scope`.
    pub fn create_effect<F>(&mut self, scope: ScopeId, run: F) -> EffectId
    where
        F: FnMut(&mut Self) + 'static,
    {
        let id = self.effects.len();
        self.effects.push(EffectNode {
            run: Box::new(run),
            deps: Vec::new(),
            depth: 1,
            dirty: true,
            alive: true,
        });
        if let Some(s) = self.scopes.get_mut(scope.0) {
            s.effects.push(EffectId(id));
        }
        self.eval_effect(id);
        EffectId(id)
    }

    /// Flushes all pending memos and effects in glitch-free topological depth order.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::ReactiveCycle`] (`DUI-E204`) if the flush exceeds
    /// [`MAX_FLUSH_PASSES`] (`64`) iterations.
    pub fn flush(&mut self) -> Result<(), DiamUiError> {
        if self.flushing {
            return Ok(());
        }
        self.flushing = true;
        let mut passes = 0_usize;
        while !self.pending_memos.is_empty() || !self.pending_effects.is_empty() {
            if passes >= MAX_FLUSH_PASSES {
                self.pending_memos.clear();
                self.pending_effects.clear();
                self.flushing = false;
                return Err(DiamUiError::ReactiveCycle);
            }
            passes = passes.saturating_add(1);

            if !self.pending_memos.is_empty() {
                let mut memos = core::mem::take(&mut self.pending_memos);
                memos.sort_by_key(|&mid| self.memos.get(mid).map_or(0, |m| m.depth));
                memos.dedup();
                for mid in memos {
                    let changed = self.eval_memo(mid);
                    if changed
                        && let Some(subs) = self.memos.get(mid).map(|m| m.subscribers.clone())
                    {
                        for sub in subs {
                            self.mark_subscriber_dirty(sub);
                        }
                    }
                }
                continue;
            }

            let mut effects = core::mem::take(&mut self.pending_effects);
            effects.sort_by_key(|&eid| self.effects.get(eid).map_or(0, |e| e.depth));
            effects.dedup();
            for eid in effects {
                self.eval_effect(eid);
            }
        }
        self.flushing = false;
        Ok(())
    }

    fn track_signal(&mut self, signal_id: usize) {
        let Some(active) = self.tracking_stack.last().copied() else {
            return;
        };
        if let Some(sig) = self.signals.get_mut(signal_id)
            && !sig.subscribers.contains(&active)
        {
            sig.subscribers.push(active);
        }
        match active {
            Subscriber::Memo(mid) => {
                if let Some(m) = self.memos.get_mut(mid)
                    && !m.deps.contains(&signal_id)
                {
                    m.deps.push(signal_id);
                }
            }
            Subscriber::Effect(eid) => {
                if let Some(e) = self.effects.get_mut(eid)
                    && !e.deps.contains(&signal_id)
                {
                    e.deps.push(signal_id);
                }
            }
        }
    }

    fn mark_subscriber_dirty(&mut self, sub: Subscriber) {
        match sub {
            Subscriber::Memo(mid) => {
                if let Some(m) = self.memos.get_mut(mid)
                    && !m.dirty
                {
                    m.dirty = true;
                    self.pending_memos.push(mid);
                }
            }
            Subscriber::Effect(eid) => {
                if let Some(e) = self.effects.get_mut(eid)
                    && e.alive
                    && !e.dirty
                {
                    e.dirty = true;
                    self.pending_effects.push(eid);
                }
            }
        }
    }

    fn eval_memo(&mut self, memo_id: usize) -> bool {
        let Some(mut compute) = self.memos.get_mut(memo_id).map(|m| {
            m.dirty = false;
            m.deps.clear();
            core::mem::replace(&mut m.compute, Box::new(|_| (Box::new(()), false)))
        }) else {
            return false;
        };
        self.tracking_stack.push(Subscriber::Memo(memo_id));
        let (val, changed) = compute(self);
        self.tracking_stack.pop();
        if let Some(m) = self.memos.get_mut(memo_id) {
            m.compute = compute;
            m.value = Some(val);
        }
        changed
    }

    fn eval_effect(&mut self, effect_id: usize) {
        let Some(mut run) = self.effects.get_mut(effect_id).and_then(|e| {
            if !e.alive {
                return None;
            }
            e.dirty = false;
            e.deps.clear();
            Some(core::mem::replace(&mut e.run, Box::new(|_| {})))
        }) else {
            return;
        };
        self.tracking_stack.push(Subscriber::Effect(effect_id));
        run(self);
        self.tracking_stack.pop();
        if let Some(e) = self.effects.get_mut(effect_id) {
            e.run = run;
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::{Runtime, ScopeId, reconcile_keyed};
    use alloc::rc::Rc;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::cell::RefCell;
    use diam_ui_core::DiamUiError;

    #[test]
    fn diamond_dependency_is_glitch_free() {
        let mut rt = Runtime::new();
        let scope = rt.create_scope(None);
        let a = rt.create_signal(1_i32);
        let b = rt.create_memo(move |r| r.get(a).unwrap() * 2);
        let c = rt.create_memo(move |r| r.get(a).unwrap() * 3);

        let observed = Rc::new(RefCell::new(Vec::new()));
        let obs_clone = Rc::clone(&observed);
        rt.create_effect(scope, move |r| {
            let bv = r.get_memo(b).unwrap();
            let cv = r.get_memo(c).unwrap();
            obs_clone.borrow_mut().push((bv, cv));
        });

        assert_eq!(*observed.borrow(), vec![(2, 3)]);
        rt.set(a, 5).unwrap();
        assert_eq!(*observed.borrow(), vec![(2, 3), (10, 15)]);
    }

    #[test]
    fn cycle_breaker_returns_e204() {
        let mut rt = Runtime::new();
        let scope = rt.create_scope(None);
        let s1 = rt.create_signal(0_i32);
        let s2 = rt.create_signal(0_i32);

        rt.create_effect(scope, move |r| {
            let v = r.get(s1).unwrap();
            let _ = r.set(s2, v + 1);
        });
        rt.create_effect(scope, move |r| {
            let v = r.get(s2).unwrap();
            let _ = r.set(s1, v + 1);
        });

        let err = rt.set(s1, 1);
        assert_eq!(err.unwrap_err(), DiamUiError::ReactiveCycle);
    }

    #[test]
    fn cleanup_and_context_work_across_scopes() {
        let mut rt = Runtime::new();
        let root = rt.create_scope(None);
        let child = rt.create_scope(Some(root));
        rt.provide_context(root, 42_u32);
        assert_eq!(rt.use_context::<u32>(child), Some(&42));

        let cleaned = Rc::new(RefCell::new(false));
        let cleaned_clone = Rc::clone(&cleaned);
        rt.on_cleanup(child, move || {
            *cleaned_clone.borrow_mut() = true;
        });

        rt.dispose_scope(root);
        assert!(*cleaned.borrow());
        assert_eq!(rt.use_context::<u32>(child), None);
        let _: ScopeId = root;
    }

    #[test]
    fn keyed_reconciler_preserves_state_on_reorder() {
        let mut items = vec![(1_u64, 100_u64), (2_u64, 200_u64), (3_u64, 300_u64)];
        reconcile_keyed(&mut items, &[3, 1, 4], |&k| k * 10);
        assert_eq!(items, vec![(3, 300), (1, 100), (4, 40)]);
    }
}