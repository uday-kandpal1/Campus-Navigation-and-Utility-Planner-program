""" Campus Navigation & Utility Planner """
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple, Any
import heapq
import math
import sys

# ----------------------
# Building ADT
# ----------------------
@dataclass
class Building:
    id: int
    name: str
    details: str

    def __repr__(self) -> str:
        return f"Building(id={self.id}, name={self.name!r}, details={self.details!r})"

    def __str__(self) -> str:
        return f"[{self.id}] {self.name} - {self.details}"

# ----------------------
# Generic TreeNode (for reuse)
# ----------------------
class TreeNode:
    def __init__(self, key: int, data: Building):
        self.key = key
        self.data = data
        self.left: Optional['TreeNode'] = None
        self.right: Optional['TreeNode'] = None

# ----------------------
# Binary Search Tree (BST)
# ----------------------
class BinarySearchTree:
    """Simple BST keyed by Building.id. Stores Building objects in nodes."""
    def __init__(self):
        self.root: Optional[TreeNode] = None

    def insert(self, building: Building) -> None:
        if self.root is None:
            self.root = TreeNode(building.id, building)
            return
        cur = self.root
        while True:
            if building.id < cur.key:
                if cur.left is None:
                    cur.left = TreeNode(building.id, building)
                    return
                cur = cur.left
            elif building.id > cur.key:
                if cur.right is None:
                    cur.right = TreeNode(building.id, building)
                    return
                cur = cur.right
            else:
                # replace existing data
                cur.data = building
                return

    def search(self, building_id: int) -> Optional[Building]:
        cur = self.root
        while cur:
            if building_id == cur.key:
                return cur.data
            elif building_id < cur.key:
                cur = cur.left
            else:
                cur = cur.right
        return None

    def _traverse(self, node: Optional[TreeNode], order: str, out: List[Building]) -> None:
        if node is None:
            return
        if order == 'pre':
            out.append(node.data)
            self._traverse(node.left, order, out)
            self._traverse(node.right, order, out)
        elif order == 'in':
            self._traverse(node.left, order, out)
            out.append(node.data)
            self._traverse(node.right, order, out)
        elif order == 'post':
            self._traverse(node.left, order, out)
            self._traverse(node.right, order, out)
            out.append(node.data)

    def inorder(self) -> List[Building]:
        res: List[Building] = []
        self._traverse(self.root, 'in', res)
        return res

    def preorder(self) -> List[Building]:
        res: List[Building] = []
        self._traverse(self.root, 'pre', res)
        return res

    def postorder(self) -> List[Building]:
        res: List[Building] = []
        self._traverse(self.root, 'post', res)
        return res

    def height(self) -> int:
        def _h(n: Optional[TreeNode]) -> int:
            if not n:
                return 0
            return 1 + max(_h(n.left), _h(n.right))
        return _h(self.root)

# ----------------------
# AVL Tree (separate, with rotation logging)
# ----------------------
class AVLNode:
    def __init__(self, key: int, data: Building):
        self.key = key
        self.data = data
        self.left: Optional['AVLNode'] = None
        self.right: Optional['AVLNode'] = None
        self.height: int = 1

class AVLTree:
    """AVL Tree storing Building objects. Records rotation events in rotation_log."""
    def __init__(self):
        self.root: Optional[AVLNode] = None
        self.rotation_log: List[str] = []

    def _get_height(self, node: Optional[AVLNode]) -> int:
        return node.height if node else 0

    def _update_height(self, node: AVLNode) -> None:
        node.height = 1 + max(self._get_height(node.left), self._get_height(node.right))

    def _balance_factor(self, node: AVLNode) -> int:
        return self._get_height(node.left) - self._get_height(node.right)

    def _rotate_right(self, y: AVLNode) -> AVLNode:
        x = y.left
        if x is None:
            return y
        T2 = x.right
        x.right = y
        y.left = T2
        self._update_height(y)
        self._update_height(x)
        self.rotation_log.append(f"RR (right-rotation) at key={y.key} -> new root key={x.key}")
        return x

    def _rotate_left(self, x: AVLNode) -> AVLNode:
        y = x.right
        if y is None:
            return x
        T2 = y.left
        y.left = x
        x.right = T2
        self._update_height(x)
        self._update_height(y)
        self.rotation_log.append(f"LL (left-rotation) at key={x.key} -> new root key={y.key}")
        return y

    def _rebalance(self, node: AVLNode) -> AVLNode:
        self._update_height(node)
        bf = self._balance_factor(node)
        # Left heavy
        if bf > 1:
            if node.left and self._balance_factor(node.left) < 0:
                # LR
                node.left = self._rotate_left(node.left)
                self.rotation_log.append(f"LR case at key={node.key}")
            # LL
            res = self._rotate_right(node)
            return res
        # Right heavy
        if bf < -1:
            if node.right and self._balance_factor(node.right) > 0:
                # RL
                node.right = self._rotate_right(node.right)
                self.rotation_log.append(f"RL case at key={node.key}")
            # RR
            res = self._rotate_left(node)
            return res
        return node

    def _insert_node(self, node: Optional[AVLNode], key: int, data: Building) -> AVLNode:
        if node is None:
            return AVLNode(key, data)
        if key < node.key:
            node.left = self._insert_node(node.left, key, data)
        elif key > node.key:
            node.right = self._insert_node(node.right, key, data)
        else:
            node.data = data
            return node
        return self._rebalance(node)

    def insert(self, building: Building) -> None:
        self.root = self._insert_node(self.root, building.id, building)

    def _traverse(self, node: Optional[AVLNode], order: str, out: List[Building]) -> None:
        if node is None:
            return
        if order == 'pre':
            out.append(node.data)
            self._traverse(node.left, order, out)
            self._traverse(node.right, order, out)
        elif order == 'in':
            self._traverse(node.left, order, out)
            out.append(node.data)
            self._traverse(node.right, order, out)
        elif order == 'post':
            self._traverse(node.left, order, out)
            self._traverse(node.right, order, out)
            out.append(node.data)

    def inorder(self) -> List[Building]:
        out: List[Building] = []
        self._traverse(self.root, 'in', out)
        return out

    def preorder(self) -> List[Building]:
        out: List[Building] = []
        self._traverse(self.root, 'pre', out)
        return out

    def postorder(self) -> List[Building]:
        out: List[Building] = []
        self._traverse(self.root, 'post', out)
        return out

    def height(self) -> int:
        return self._get_height(self.root)

# ----------------------
# Graph Module (adjacency list + matrix kept in sync)
# ----------------------
class CampusGraph:
    """Graph class that maintains both adjacency list and adjacency matrix.
    Nodes are building IDs. Also keeps building metadata in a dict.
    """
    def __init__(self):
        self.buildings: Dict[int, Building] = {}
        self.adj_list: Dict[int, List[Tuple[int, float]]] = {}
        # matrix will be lazily built or updated via sync when requested
        self._matrix_cache: Optional[Tuple[List[int], List[List[float]]]] = None

    def add_building(self, building: Building) -> None:
        self.buildings[building.id] = building
        if building.id not in self.adj_list:
            self.adj_list[building.id] = []
        self._matrix_cache = None

    def add_edge(self, id1: int, id2: int, distance: float = 1.0, undirected: bool = True) -> None:
        if id1 not in self.adj_list or id2 not in self.adj_list:
            raise ValueError("Both buildings must be added to graph first")
        self.adj_list[id1].append((id2, float(distance)))
        if undirected:
            self.adj_list[id2].append((id1, float(distance)))
        self._matrix_cache = None

    def adjacency_matrix(self) -> Tuple[List[int], List[List[float]]]:
        if self._matrix_cache is not None:
            return self._matrix_cache
        ids = sorted(self.buildings.keys())
        idx = {bid: i for i, bid in enumerate(ids)}
        n = len(ids)
        mat = [[math.inf] * n for _ in range(n)]
        for i in range(n):
            mat[i][i] = 0.0
        for u, neighbors in self.adj_list.items():
            for v, w in neighbors:
                mat[idx[u]][idx[v]] = w
        self._matrix_cache = (ids, mat)
        return self._matrix_cache

    # BFS
    def bfs(self, start_id: int) -> List[int]:
        if start_id not in self.adj_list:
            return []
        visited = set()
        q: List[int] = [start_id]
        order: List[int] = []
        visited.add(start_id)
        while q:
            cur = q.pop(0)
            order.append(cur)
            for v, _ in self.adj_list[cur]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        return order

    # DFS (iterative)
    def dfs(self, start_id: int) -> List[int]:
        if start_id not in self.adj_list:
            return []
        visited = set()
        stack: List[int] = [start_id]
        order: List[int] = []
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            order.append(cur)
            for v, _ in reversed(self.adj_list[cur]):
                if v not in visited:
                    stack.append(v)
        return order

# ----------------------
# Algorithms Module (Dijkstra, Kruskal). Implemented as pure functions so they can be reused.
# ----------------------

def dijkstra(graph: CampusGraph, source_id: int) -> Tuple[Dict[int, float], Dict[int, Optional[int]]]:
    if source_id not in graph.adj_list:
        raise ValueError("Source not in graph")
    dist: Dict[int, float] = {bid: math.inf for bid in graph.buildings}
    parent: Dict[int, Optional[int]] = {bid: None for bid in graph.buildings}
    dist[source_id] = 0.0
    heap: List[Tuple[float, int]] = [(0.0, source_id)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, w in graph.adj_list[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(heap, (nd, v))
    return dist, parent


def shortest_path(graph: CampusGraph, source: int, target: int) -> Tuple[List[int], float]:
    dist, parent = dijkstra(graph, source)
    if dist.get(target, math.inf) == math.inf:
        return [], math.inf
    path: List[int] = []
    cur: Optional[int] = target
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return path, dist[target]


def kruskal_mst(graph: CampusGraph) -> Tuple[List[Tuple[int, int, float]], float]:
    # Gather undirected edges once
    seen = set()
    edges: List[Tuple[float, int, int]] = []
    for u, nbrs in graph.adj_list.items():
        for v, w in nbrs:
            if (v, u) in seen:
                continue
            seen.add((u, v))
            edges.append((w, u, v))
    edges.sort(key=lambda x: x[0])

    parent: Dict[int, int] = {}
    rank: Dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(x: int, y: int) -> bool:
        rx, ry = find(x), find(y)
        if rx == ry:
            return False
        rank.setdefault(rx, 0)
        rank.setdefault(ry, 0)
        if rank[rx] < rank[ry]:
            parent[rx] = ry
        else:
            parent[ry] = rx
            if rank[rx] == rank[ry]:
                rank[rx] += 1
        return True

    mst_edges: List[Tuple[int, int, float]] = []
    total = 0.0
    for w, u, v in edges:
        if union(u, v):
            mst_edges.append((u, v, w))
            total += w
    return mst_edges, total

# ----------------------
# Expression Tree (infix -> postfix -> expression tree -> evaluate)
# ----------------------
class ExpressionTree:
    OPERATORS = set(['+', '-', '*', '/', '^'])

    def _precedence(self, op: str) -> int:
        if op == '^':
            return 4
        if op in ('*', '/'):
            return 3
        if op in ('+', '-'):
            return 2
        return 0

    def _is_operator(self, tok: str) -> bool:
        return tok in self.OPERATORS

    def _tokenize(self, expr: str) -> List[str]:
        tokens: List[str] = []
        i = 0
        s = expr.replace(' ', '')
        while i < len(s):
            c = s[i]
            if c.isdigit() or c == '.':
                j = i
                while j < len(s) and (s[j].isdigit() or s[j] == '.'):
                    j += 1
                tokens.append(s[i:j])
                i = j
            elif c in self.OPERATORS or c in '()':
                tokens.append(c)
                i += 1
            else:
                raise ValueError(f"Unsupported character in expression: '{c}'")
        return tokens

    def _infix_to_postfix(self, expr: str) -> List[str]:
        tokens = self._tokenize(expr)
        out: List[str] = []
        stack: List[str] = []
        for tok in tokens:
            if tok.replace('.', '', 1).isdigit():
                out.append(tok)
            elif tok in self.OPERATORS:
                while stack and stack[-1] != '(' and (
                    (self._precedence(stack[-1]) > self._precedence(tok)) or
                    (self._precedence(stack[-1]) == self._precedence(tok) and tok != '^')
                ):
                    out.append(stack.pop())
                stack.append(tok)
            elif tok == '(':
                stack.append(tok)
            elif tok == ')':
                while stack and stack[-1] != '(':
                    out.append(stack.pop())
                if not stack:
                    raise ValueError('Mismatched parentheses')
                stack.pop()
        while stack:
            if stack[-1] in '()':
                raise ValueError('Mismatched parentheses')
            out.append(stack.pop())
        return out

    class _Node:
        def __init__(self, val: str, left: Optional['ExpressionTree._Node'] = None, right: Optional['ExpressionTree._Node'] = None):
            self.val = val
            self.left = left
            self.right = right

    def build(self, infix_expression: str) -> _Node:
        postfix = self._infix_to_postfix(infix_expression)
        stack: List[ExpressionTree._Node] = []
        for tok in postfix:
            if tok.replace('.', '', 1).isdigit():
                stack.append(ExpressionTree._Node(tok))
            elif tok in self.OPERATORS:
                if len(stack) < 2:
                    raise ValueError('Invalid expression')
                r = stack.pop()
                l = stack.pop()
                stack.append(ExpressionTree._Node(tok, left=l, right=r))
            else:
                raise ValueError(f'Unknown token {tok}')
        if len(stack) != 1:
            raise ValueError('Invalid expression')
        return stack[0]

    def _eval_node(self, node: _Node) -> float:
        if node is None:
            raise ValueError('Empty node')
        if not self._is_operator(node.val):
            return float(node.val)
        L = self._eval_node(node.left)
        R = self._eval_node(node.right)
        if node.val == '+':
            return L + R
        if node.val == '-':
            return L - R
        if node.val == '*':
            return L * R
        if node.val == '/':
            if R == 0:
                raise ZeroDivisionError('Division by zero')
            return L / R
        if node.val == '^':
            return L ** R
        raise ValueError('Unknown operator')

    def evaluate(self, infix_expression: str) -> float:
        root = self.build(infix_expression)
        return self._eval_node(root)

# ----------------------
# Integration Layer: CampusPlanner
# ----------------------
class CampusPlanner:
    """High-level API that composes trees, graph, and expression evaluator for the assignment."""
    def __init__(self):
        self.bst = BinarySearchTree()
        self.avl = AVLTree()
        self.graph = CampusGraph()
        self.expr = ExpressionTree()

    # Tree/ADT methods
    def add_building_record(self, building: Building) -> None:
        """Insert into BST and AVL, and add to graph metadata.
        The graph node is added but edges must be added separately.
        """
        self.bst.insert(building)
        self.avl.insert(building)
        self.graph.add_building(building)

    def list_campus_locations(self, tree: str = 'bst', order: str = 'in') -> List[Building]:
        """List buildings using specified tree ('bst' or 'avl') and traversal order ('in','pre','post')."""
        t = tree.lower()
        o = order.lower()
        if t == 'bst':
            if o == 'in': return self.bst.inorder()
            if o == 'pre': return self.bst.preorder()
            if o == 'post': return self.bst.postorder()
        elif t == 'avl':
            if o == 'in': return self.avl.inorder()
            if o == 'pre': return self.avl.preorder()
            if o == 'post': return self.avl.postorder()
        raise ValueError("Invalid tree or order")

    # Graph / navigation methods
    def construct_campus_graph(self, edges: List[Tuple[int, int, float]]) -> None:
        """edges: list of (id1, id2, distance) -- adds undirected edges to the graph."""
        for u, v, w in edges:
            self.graph.add_edge(u, v, w)

    def find_optimal_path(self, start_id: int, end_id: int) -> Tuple[List[int], float]:
        return shortest_path(self.graph, start_id, end_id)

    def plan_utility_layout(self) -> Tuple[List[Tuple[int, int, float]], float]:
        return kruskal_mst(self.graph)

    # Expression evaluation
    def evaluate_energy_expression(self, expr_str: str) -> float:
        return self.expr.evaluate(expr_str)

    # Debug / analysis helpers
    def compare_tree_heights(self) -> Tuple[int, int]:
        return (self.bst.height(), self.avl.height())

    def avl_rotation_log(self) -> List[str]:
        return list(self.avl.rotation_log)

# Demo & CLI-like example

def demo():
    print("=== Campus Planner: Full Python Implementation Demo ===")
    planner = CampusPlanner()

    # sample buildings
    buildings = [
        Building(10, "Library", "Main Library - 3 floors"),
        Building(5, "Admin", "Administration Block"),
        Building(20, "CSE", "Computer Science Dept."),
        Building(15, "Cafeteria", "Food court"),
        Building(2, "Gym", "Sports Complex"),
        Building(8, "Auditorium", "Seminar Hall"),
        Building(30, "Hostel A", "Student Residence"),
    ]
    print('\nAdding building records to BST, AVL, and Graph metadata...')
    for b in buildings:
        planner.add_building_record(b)
    print('\nTraversal outputs:')
    print(' BST inorder:')
    for b in planner.list_campus_locations(tree='bst', order='in'):
        print('  ', b)
    print(' AVL inorder:')
    for b in planner.list_campus_locations(tree='avl', order='in'):
        print('  ', b)
    bst_h, avl_h = planner.compare_tree_heights()
    print(f"\nHeights: BST={bst_h}, AVL={avl_h}")
    print('\nAVL rotation log:')
    for r in planner.avl_rotation_log():
        print('  ', r)
    # construct graph edges
    edges = [
        (10, 5, 50),
        (10, 8, 30),
        (5, 2, 40),
        (5, 15, 20),
        (20, 15, 25),
        (20, 8, 35),
        (30, 20, 60),
    ]
    planner.construct_campus_graph(edges)
    print('\nAdjacency list:')
    for uid, nbrs in planner.graph.adj_list.items():
        print(f"  {uid} -> ", ", ".join(f"({v},{w})" for v,w in nbrs))
    ids, mat = planner.graph.adjacency_matrix()
    print('\nAdjacency matrix (ids order):', ids)
    print('Matrix:')
    for row in mat:
        print('  ', [('-' if x == math.inf else x) for x in row])
    print('\nBFS from Library(10):', planner.graph.bfs(10))
    print('DFS from Library(10):', planner.graph.dfs(10))
    print('\nDijkstra: shortest path from Admin(5) to Hostel A(30):')
    path, dist = planner.find_optimal_path(5, 30)
    if path:
        print('  Path:', ' -> '.join(str(p) for p in path), f', Distance={dist}')
    else:
        print('  No path found')
    print('\nKruskal MST (utility layout):')
    mst_edges, total_cost = planner.plan_utility_layout()
    print('  MST Edges:')
    for u, v, w in mst_edges:
        print('   ', u, '-', v, ':', w)
    print('  Total cost =', total_cost)
    print('\nExpression Tree (energy bill) evaluation:')
    expr = '((1200 + 300) * 0.1) + (50 ^ 1) - 10'
    value = planner.evaluate_energy_expression(expr)
    print('  Expression:', expr)
    print('  Value =', value)
    print('\nDemo complete. You can now use CampusPlanner API to add/remove buildings, add edges, and run algorithms.')
if __name__ == '__main__':
    demo()
