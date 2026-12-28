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

//! Retained node hierarchy with explicit iterative traversal stacks capped at depth `256`.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use crate::arena::{Arena, NodeId};
use crate::dirty::DirtyFlags;
use crate::error::DiamUiError;
use crate::geometry::Rect;

/// Hard maximum traversal depth to guarantee bounded stack usage.
pub const MAX_TREE_DEPTH: usize = 256;

/// Structural metadata for a single node in [`NodeTree`].
#[derive(Clone, Debug)]
pub struct TreeNode {
    /// Parent node handle, if attached.
    pub parent: Option<NodeId>,
    /// First child node handle.
    pub first_child: Option<NodeId>,
    /// Last child node handle.
    pub last_child: Option<NodeId>,
    /// Previous sibling handle.
    pub prev_sibling: Option<NodeId>,
    /// Next sibling handle.
    pub next_sibling: Option<NodeId>,
    /// Invalidation flags for this node.
    pub dirty: DirtyFlags,
    /// Arranged layout rectangle in logical/physical coordinates.
    pub bounds: Rect,
}

impl Default for TreeNode {
    fn default() -> Self {
        Self::new()
    }
}

impl TreeNode {
    /// Creates an empty detached tree node.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            parent: None,
            first_child: None,
            last_child: None,
            prev_sibling: None,
            next_sibling: None,
            dirty: DirtyFlags::ALL,
            bounds: Rect::ZERO,
        }
    }
}

/// Arena-backed retained UI tree.
#[derive(Debug, Default)]
pub struct NodeTree {
    arena: Arena<TreeNode>,
    root: Option<NodeId>,
}

impl NodeTree {
    /// Creates an empty node tree.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            arena: Arena::new(),
            root: None,
        }
    }

    /// Returns the number of live nodes in the tree.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.arena.len()
    }

    /// Returns `true` if the tree has no nodes.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.arena.is_empty()
    }

    /// Returns the root node handle, if set.
    #[must_use]
    pub const fn root(&self) -> Option<NodeId> {
        self.root
    }

    /// Sets the root node handle.
    pub const fn set_root(&mut self, root: Option<NodeId>) {
        self.root = root;
    }

    /// Inserts a new detached node and returns its [`NodeId`].
    ///
    /// # Errors
    ///
    /// Returns any allocation or capacity error from the underlying arena.
    pub fn create_node(&mut self) -> Result<NodeId, DiamUiError> {
        self.arena.insert(TreeNode::new())
    }

    /// Returns a shared reference to a node's structural metadata.
    #[must_use]
    pub fn get(&self, id: NodeId) -> Option<&TreeNode> {
        self.arena.get(id)
    }

    /// Returns a mutable reference to a node's structural metadata.
    #[must_use]
    pub fn get_mut(&mut self, id: NodeId) -> Option<&mut TreeNode> {
        self.arena.get_mut(id)
    }

    /// Appends `child` as the last child of `parent`.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::InvalidHandle`] if either handle is invalid or `parent == child`.
    pub fn append_child(&mut self, parent: NodeId, child: NodeId) -> Result<(), DiamUiError> {
        if parent == child {
            return Err(DiamUiError::InvalidHandle);
        }
        if !self.arena.contains(parent) || !self.arena.contains(child) {
            return Err(DiamUiError::InvalidHandle);
        }
        self.detach(child);

        let prev_last = self.arena.get(parent).and_then(|p| p.last_child);
        if let Some(child_node) = self.arena.get_mut(child) {
            child_node.parent = Some(parent);
            child_node.prev_sibling = prev_last;
            child_node.next_sibling = None;
        }
        if let Some(last_id) = prev_last {
            if let Some(last_node) = self.arena.get_mut(last_id) {
                last_node.next_sibling = Some(child);
            }
        } else if let Some(parent_node) = self.arena.get_mut(parent) {
            parent_node.first_child = Some(child);
        }
        if let Some(parent_node) = self.arena.get_mut(parent) {
            parent_node.last_child = Some(child);
            parent_node
                .dirty
                .insert(DirtyFlags::MEASURE | DirtyFlags::ARRANGE);
        }
        Ok(())
    }

    /// Detaches `node` from its parent without removing it from the arena.
    pub fn detach(&mut self, node: NodeId) {
        let Some(info) = self.arena.get(node).cloned() else {
            return;
        };
        if let Some(prev) = info.prev_sibling
            && let Some(prev_node) = self.arena.get_mut(prev)
        {
            prev_node.next_sibling = info.next_sibling;
        }
        if let Some(next) = info.next_sibling
            && let Some(next_node) = self.arena.get_mut(next)
        {
            next_node.prev_sibling = info.prev_sibling;
        }
        if let Some(parent) = info.parent
            && let Some(parent_node) = self.arena.get_mut(parent)
        {
            if parent_node.first_child == Some(node) {
                parent_node.first_child = info.next_sibling;
            }
            if parent_node.last_child == Some(node) {
                parent_node.last_child = info.prev_sibling;
            }
        }
        if let Some(self_node) = self.arena.get_mut(node) {
            self_node.parent = None;
            self_node.prev_sibling = None;
            self_node.next_sibling = None;
        }
    }

    /// Removes `node` from its parent and deletes it from the arena.
    pub fn remove_node(&mut self, node: NodeId) -> Option<TreeNode> {
        self.detach(node);
        if self.root == Some(node) {
            self.root = None;
        }
        self.arena.remove(node)
    }

    /// Collects the direct children of `parent` into `out`.
    pub fn children_into(&self, parent: NodeId, out: &mut Vec<NodeId>) {
        out.clear();
        let mut cursor = self.arena.get(parent).and_then(|n| n.first_child);
        while let Some(child_id) = cursor {
            out.push(child_id);
            cursor = self.arena.get(child_id).and_then(|n| n.next_sibling);
        }
    }

    /// Marks `flags` on `node` and propagates them up to the root.
    pub fn mark_dirty(&mut self, node: NodeId, flags: DirtyFlags) {
        let mut cursor = Some(node);
        let mut depth = 0_usize;
        while let Some(id) = cursor {
            if depth >= MAX_TREE_DEPTH {
                break;
            }
            if let Some(n) = self.arena.get_mut(id) {
                n.dirty.insert(flags);
                cursor = n.parent;
            } else {
                break;
            }
            depth = depth.saturating_add(1);
        }
    }

    /// Performs an explicit iterative pre-order traversal starting at `start`.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::MaxDepthExceeded`] if the traversal depth exceeds [`MAX_TREE_DEPTH`].
    pub fn traverse_preorder<F>(&self, start: NodeId, mut visit: F) -> Result<(), DiamUiError>
    where
        F: FnMut(NodeId, usize),
    {
        let mut stack = vec![(start, 0_usize)];
        let mut children_buf = Vec::new();
        while let Some((node_id, depth)) = stack.pop() {
            if depth > MAX_TREE_DEPTH {
                return Err(DiamUiError::MaxDepthExceeded);
            }
            visit(node_id, depth);
            self.children_into(node_id, &mut children_buf);
            for child in children_buf.iter().rev() {
                stack.push((*child, depth.saturating_add(1)));
            }
        }
        Ok(())
    }

    /// Performs an explicit iterative post-order traversal starting at `start`.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::MaxDepthExceeded`] if the traversal depth exceeds [`MAX_TREE_DEPTH`].
    pub fn traverse_postorder<F>(&self, start: NodeId, mut visit: F) -> Result<(), DiamUiError>
    where
        F: FnMut(NodeId, usize),
    {
        let mut stack = vec![(start, 0_usize, false)];
        let mut children_buf = Vec::new();
        while let Some((node_id, depth, visited)) = stack.pop() {
            if depth > MAX_TREE_DEPTH {
                return Err(DiamUiError::MaxDepthExceeded);
            }
            if visited {
                visit(node_id, depth);
            } else {
                stack.push((node_id, depth, true));
                self.children_into(node_id, &mut children_buf);
                for child in children_buf.iter().rev() {
                    stack.push((*child, depth.saturating_add(1), false));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{MAX_TREE_DEPTH, NodeTree};
    use crate::error::DiamUiError;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn preorder_and_postorder_traversal() {
        let mut tree = NodeTree::new();
        let root = tree.create_node().unwrap();
        let a = tree.create_node().unwrap();
        let b = tree.create_node().unwrap();
        let a1 = tree.create_node().unwrap();
        tree.append_child(root, a).unwrap();
        tree.append_child(root, b).unwrap();
        tree.append_child(a, a1).unwrap();

        let mut pre = Vec::new();
        tree.traverse_preorder(root, |id, _| pre.push(id)).unwrap();
        assert_eq!(pre, vec![root, a, a1, b]);

        let mut post = Vec::new();
        tree.traverse_postorder(root, |id, _| post.push(id))
            .unwrap();
        assert_eq!(post, vec![a1, a, b, root]);
    }

    #[test]
    fn enforces_max_tree_depth() {
        let mut tree = NodeTree::new();
        let root = tree.create_node().unwrap();
        let mut parent = root;
        for _ in 0..=MAX_TREE_DEPTH {
            let child = tree.create_node().unwrap();
            tree.append_child(parent, child).unwrap();
            parent = child;
        }
        let res = tree.traverse_preorder(root, |_, _| {});
        assert_eq!(res.unwrap_err(), DiamUiError::MaxDepthExceeded);
    }
}