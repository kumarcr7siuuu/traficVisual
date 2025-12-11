import math
import random
import heapq
import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set, Tuple, Any
from collections import deque

# === VISUALIZATION LIBRARIES ===
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# ============ EXISTING DATA STRUCTURES (Unchanged) ============

@dataclass
class EdgeQuality:
    distance: float
    traffic: float
    turns: float
    bad_quality: float
    low_avg_speed: float
    narrow_road: float

    def get_total_score(self) -> float:
        return (self.distance + self.traffic + self.turns +
                self.bad_quality + self.low_avg_speed + self.narrow_road)

    def is_priority_violated(self, traffic_threshold: float = 7.0, distance_threshold: float = 8.5) -> bool:
        if self.traffic > traffic_threshold: return True
        if self.distance > distance_threshold: return True
        return False


@dataclass
class Node:
    name: str
    z_axis: int
    connected_nodes: List['Edge'] = field(default_factory=list)

    def __hash__(self):
        return hash(self.name) * 31 + self.z_axis

    def __eq__(self, other):
        if self is other: return True
        if not isinstance(other, Node): return False
        return self.name == other.name and self.z_axis == other.z_axis

    def __repr__(self):
        return f"Node({self.name})"


@dataclass
class Edge:
    from_node: Node
    to_node: Optional[Node]
    weight: float
    quality: EdgeQuality
    base_traffic: float = 0.0

    def __post_init__(self):
        if self.base_traffic == 0.0:
            self.base_traffic = self.quality.traffic

    def get_effective_weight(self) -> float:
        if self.quality.is_priority_violated():
            return self.weight * 10.0 + self.quality.get_total_score() * 5.0
        return self.weight + self.quality.get_total_score()


@dataclass(order=True)
class SearchEdge:
    total_cost: float
    edge: Edge = field(compare=False)
    is_forward: bool = field(compare=False)


# ============ USER & TRAFFIC MANAGEMENT ============

@dataclass
class User:
    id: int
    traffic_load: float = field(default_factory=lambda: random.uniform(0.05, 0.3))
    current_route: List[Node] = field(default_factory=list)
    current_edge_index: int = 0
    progress_on_edge: float = 0.0
    travel_speed: float = field(default_factory=lambda: random.uniform(0.8, 1.2))
    is_active: bool = True
    needs_reroute: bool = False

    def get_current_edge(self) -> Optional[Tuple[Node, Node]]:
        if len(self.current_route) < 2 or self.current_edge_index >= len(self.current_route) - 1:
            return None
        return (self.current_route[self.current_edge_index], self.current_route[self.current_edge_index + 1])

    def has_reached_destination(self) -> bool:
        return self.current_edge_index >= len(self.current_route) - 1


class TrafficManager:
    def __init__(self, graph_root: Node):
        self.graph_root = graph_root
        self.edge_traffic_map: Dict[str, List[int]] = {}
        self.users: List[User] = []
        self.simulation_time = 0.0
        self.traffic_history: Dict[str, List[float]] = {}
        self.reroute_count: Dict[int, int] = {}

        # Init BFS for map structure
        visited = set()
        queue = deque([graph_root])
        while queue:
            current = queue.popleft()
            if current in visited: continue
            visited.add(current)
            for edge in current.connected_nodes:
                if edge.to_node:
                    edge_key = self._get_edge_key(edge.from_node, edge.to_node)
                    self.edge_traffic_map[edge_key] = []
                    self.traffic_history[edge_key] = [edge.quality.traffic]
                    queue.append(edge.to_node)

    def _get_edge_key(self, from_node: Node, to_node: Node) -> str:
        return f"{from_node.name}->{to_node.name}"

    def _find_edge(self, from_node: Node, to_node: Node) -> Optional[Edge]:
        for edge in from_node.connected_nodes:
            if edge.to_node == to_node: return edge
        return None

    def add_user_to_edge(self, from_node: Node, to_node: Node, user_id: int):
        edge_key = self._get_edge_key(from_node, to_node)
        users_list = self.edge_traffic_map.get(edge_key)
        if users_list is not None and user_id not in users_list:
            users_list.append(user_id)
            self._update_edge_traffic(from_node, to_node)

    def remove_user_from_edge(self, from_node: Node, to_node: Node, user_id: int):
        edge_key = self._get_edge_key(from_node, to_node)
        users_list = self.edge_traffic_map.get(edge_key)
        if users_list is not None and user_id in users_list:
            users_list.remove(user_id)
            self._update_edge_traffic(from_node, to_node)

    def _update_edge_traffic(self, from_node: Node, to_node: Node):
        edge = self._find_edge(from_node, to_node)
        if not edge: return
        edge_key = self._get_edge_key(from_node, to_node)
        users_on_edge = self.edge_traffic_map.get(edge_key, [])
        user_traffic_load = sum(
            next((u.traffic_load for u in self.users if u.id == uid), 0)
            for uid in users_on_edge
        )
        edge.quality.traffic = min(10.0, edge.base_traffic + user_traffic_load)
        if edge_key in self.traffic_history:
            self.traffic_history[edge_key].append(edge.quality.traffic)

    def create_user(self, start_node: Node, end_node: Node) -> User:
        user_id = len(self.users)
        path_names = path_finder_bidirectional(self.graph_root, start_node.name, end_node.name)
        route = [find_node_by_name(self.graph_root, name) for name in path_names if
                 find_node_by_name(self.graph_root, name)]
        user = User(id=user_id, current_route=route)
        self.users.append(user)
        self.reroute_count[user_id] = 0
        if len(route) >= 2:
            self.add_user_to_edge(route[0], route[1], user_id)
        return user

    def move_user(self, user: User, time_step: float = 0.1):
        if not user.is_active or user.has_reached_destination():
            user.is_active = False
            return
        current_edge_pair = user.get_current_edge()
        if not current_edge_pair: return
        from_node, to_node = current_edge_pair

        user.progress_on_edge += time_step * user.travel_speed
        if user.progress_on_edge >= 1.0:
            self.remove_user_from_edge(from_node, to_node, user.id)
            user.current_edge_index += 1
            user.progress_on_edge = 0.0
            if not user.has_reached_destination():
                next_edge = user.get_current_edge()
                if next_edge:
                    self.add_user_to_edge(next_edge[0], next_edge[1], user.id)
                else:
                    user.is_active = False
            else:
                user.is_active = False

        if (user.progress_on_edge % 0.1) < time_step and not user.has_reached_destination():
            self._check_and_reroute(user)

    def _check_and_reroute(self, user: User):
        if len(user.current_route) < 2: return
        current_pos = user.current_route[user.current_edge_index]
        destination = user.current_route[-1]
        new_path_names = path_finder_bidirectional(self.graph_root, current_pos.name, destination.name)
        new_route = [find_node_by_name(self.graph_root, name) for name in new_path_names if
                     find_node_by_name(self.graph_root, name)]

        if len(new_route) > 0 and self._should_reroute(user.current_route, new_route, user.current_edge_index):
            curr_edge = user.get_current_edge()
            if curr_edge: self.remove_user_from_edge(curr_edge[0], curr_edge[1], user.id)
            user.current_route = new_route
            user.current_edge_index = 0
            user.progress_on_edge = 0.0
            self.reroute_count[user.id] = self.reroute_count.get(user.id, 0) + 1
            if len(new_route) >= 2: self.add_user_to_edge(new_route[0], new_route[1], user.id)

    def _should_reroute(self, old_route: List[Node], new_route: List[Node], current_index: int) -> bool:
        if current_index + 2 >= len(old_route): return False
        next_nodes_old = old_route[current_index + 1: current_index + 4]
        next_nodes_new = new_route[1: 4]
        different_nodes = sum(1 for n1, n2 in zip(next_nodes_old, next_nodes_new) if n1 != n2)
        return different_nodes >= 2

    def simulate_time_step(self, time_step: float = 0.1):
        self.simulation_time += time_step
        for user in [u for u in self.users if u.is_active]:
            self.move_user(user, time_step)

    def get_users(self) -> List[User]:
        return list(self.users)


# ============ GRAPH HELPER FUNCTIONS ============

def find_node_by_name(start: Node, name: str) -> Optional[Node]:
    visited = set()
    queue = deque([start])
    while queue:
        current = queue.popleft()
        if current in visited: continue
        visited.add(current)
        if current.name == name: return current
        for edge in current.connected_nodes:
            if edge.to_node: queue.append(edge.to_node)
    return None


def find_max_z_axis(start: Node) -> int:
    visited, queue, max_z = set(), deque([start]), start.z_axis
    while queue:
        current = queue.popleft()
        if current in visited: continue
        visited.add(current)
        if current.z_axis > max_z: max_z = current.z_axis
        for edge in current.connected_nodes:
            if edge.to_node: queue.append(edge.to_node)
    return max_z


def reverse_heuristic(node: Node, max_z: int) -> int:
    return abs(max_z - node.z_axis)


def path_finder_bidirectional(graph_root: Node, start_node_name: str, destination_name: str) -> List[str]:
    start_node = find_node_by_name(graph_root, start_node_name)
    destination_node = find_node_by_name(graph_root, destination_name)
    if not start_node or not destination_node: return []
    if start_node.name == destination_name: return [start_node.name]

    max_z = find_max_z_axis(start_node)
    forward_visited, forward_parent, forward_cost = set(), {}, {}
    backward_visited, backward_parent, backward_cost = set(), {}, {}
    forward_pq, backward_pq = [], []

    forward_visited.add(start_node)
    forward_cost[start_node] = 0.0
    for edge in start_node.connected_nodes:
        if edge.to_node:
            heapq.heappush(forward_pq, SearchEdge(edge.get_effective_weight(), edge, True))

    backward_visited.add(destination_node)
    backward_cost[destination_node] = 0.0
    for edge in destination_node.connected_nodes:
        if edge.to_node:
            rev_cost = edge.get_effective_weight() - edge.to_node.z_axis + reverse_heuristic(edge.to_node, max_z)
            heapq.heappush(backward_pq, SearchEdge(rev_cost, edge, False))

    meeting_node = None
    while forward_pq or backward_pq:
        if forward_pq:
            current = heapq.heappop(forward_pq)
            to_node = current.edge.to_node
            if to_node and to_node not in forward_visited:
                forward_visited.add(to_node)
                forward_parent[to_node] = current.edge.from_node
                forward_cost[to_node] = forward_cost.get(current.edge.from_node,
                                                         0.0) + current.edge.weight - to_node.z_axis
                if to_node in backward_visited:
                    meeting_node = to_node
                    break
                for edge in to_node.connected_nodes:
                    if edge.to_node and edge.to_node not in forward_visited:
                        heapq.heappush(forward_pq,
                                       SearchEdge(forward_cost[to_node] + edge.get_effective_weight(), edge, True))

        if backward_pq:
            current = heapq.heappop(backward_pq)
            to_node = current.edge.to_node
            if to_node and to_node not in backward_visited:
                backward_visited.add(to_node)
                backward_parent[to_node] = current.edge.from_node
                backward_cost[to_node] = backward_cost.get(current.edge.from_node,
                                                           0.0) + current.edge.weight - reverse_heuristic(to_node,
                                                                                                          max_z)
                if to_node in forward_visited:
                    meeting_node = to_node
                    break
                for edge in to_node.connected_nodes:
                    if edge.to_node and edge.to_node not in backward_visited:
                        rev_cost = (backward_cost[
                                        to_node] + edge.get_effective_weight() - edge.to_node.z_axis + reverse_heuristic(
                            edge.to_node, max_z))
                        heapq.heappush(backward_pq, SearchEdge(rev_cost, edge, False))

    path = []
    if meeting_node:
        curr = meeting_node
        temp_path = []
        while curr: temp_path.append(curr); curr = forward_parent.get(curr)
        path.extend([n.name for n in reversed(temp_path)])
        curr = backward_parent.get(meeting_node)
        while curr: path.append(curr.name); curr = backward_parent.get(curr)
    return path


# ============ NEW: VISUALIZATION MANAGER ============

def create_mock_graph() -> Node:
    # (Same node creation logic as previous code)
    CityCenter = Node("City_Center", z_axis=15)
    MainSquare = Node("Main_Square", z_axis=12)
    TrainStation = Node("Train_Station", z_axis=10)
    BusTerminal = Node("Bus_Terminal", z_axis=8)
    FinancialHub = Node("Financial_Hub", z_axis=18)
    TechPark = Node("Tech_Park", z_axis=14)
    OfficeComplex = Node("Office_Complex", z_axis=16)
    NorthResidential = Node("North_Residential", z_axis=5)
    SouthResidential = Node("South_Residential", z_axis=4)
    EastSuburb = Node("East_Suburb", z_axis=3)
    WestSuburb = Node("West_Suburb", z_axis=3)
    MallDistrict = Node("Mall_District", z_axis=7)
    MarketArea = Node("Market_Area", z_axis=6)
    ShoppingStreet = Node("Shopping_Street", z_axis=8)
    IndustrialZone = Node("Industrial_Zone", z_axis=2)
    Airport = Node("Airport", z_axis=20)
    CargoHub = Node("Cargo_Hub", z_axis=4)
    CentralPark = Node("Central_Park", z_axis=5)
    Riverfront = Node("Riverfront", z_axis=1)
    Stadium = Node("Stadium", z_axis=10)
    University = Node("University", z_axis=8)
    Hospital = Node("Hospital", z_axis=9)
    SchoolDistrict = Node("School_District", z_axis=6)
    HighwayNorth = Node("Highway_North", z_axis=22)
    HighwaySouth = Node("Highway_South", z_axis=20)
    HighwayEast = Node("Highway_East", z_axis=21)

    def Connect(src, dest, w, d, t, turns, bq, speed, nr):
        q1 = EdgeQuality(d, t, turns, bq, speed, nr)
        q2 = EdgeQuality(d, t, turns, bq, speed, nr)
        src.connected_nodes.append(Edge(src, dest, w + dest.z_axis, q1))
        dest.connected_nodes.append(Edge(dest, src, w + src.z_axis, q2))

    # [Standard Connections - Same as before]
    Connect(CityCenter, MainSquare, 2.0, 4.0, 8.5, 3.0, 4.0, 7.0, 5.0)
    Connect(CityCenter, FinancialHub, 3.0, 5.0, 9.0, 4.0, 3.0, 8.0, 6.0)
    Connect(MainSquare, BusTerminal, 1.5, 3.0, 6.0, 2.0, 2.0, 5.0, 3.0)
    Connect(FinancialHub, TechPark, 4.0, 6.0, 8.0, 3.0, 2.0, 7.0, 4.0)
    Connect(FinancialHub, OfficeComplex, 2.0, 4.0, 9.5, 5.0, 3.0, 8.5, 5.0)
    Connect(TechPark, OfficeComplex, 3.0, 5.0, 7.0, 3.0, 2.0, 6.0, 3.0)
    Connect(NorthResidential, University, 3.0, 5.0, 3.0, 2.0, 2.0, 3.0, 2.0)
    Connect(MallDistrict, ShoppingStreet, 2.0, 3.5, 7.0, 3.0, 3.0, 6.0, 4.0)
    Connect(HighwayNorth, FinancialHub, 3.0, 5.0, 7.0, 2.0, 2.0, 5.0, 3.0)
    Connect(TrainStation, University, 3.5, 5.5, 5.5, 3.0, 3.0, 5.0, 4.0)
    Connect(CityCenter, Airport, 8.0, 9.0, 3.0, 1.0, 1.0, 2.0, 1.0)
    # Adding a few more connections to ensure graph connectivity for the visual demo
    Connect(MainSquare, TechPark, 5.0, 5.0, 5.0, 2.0, 2.0, 5.0, 3.0)
    Connect(BusTerminal, MallDistrict, 4.0, 4.0, 4.0, 2.0, 2.0, 4.0, 2.0)

    return CityCenter


import matplotlib.cm as cm
import matplotlib.colors as mcolors


# ... [Keep previous Data Classes & TrafficManager as is] ...

# ============ UPDATED VISUALIZER ============

class GraphVisualizer:
    def __init__(self, root_node: Node):
        self.root_node = root_node
        self.G = nx.DiGraph()
        self.pos = {}
        self._build_networkx_graph()

        # Define Color Map: Green (Low) -> Yellow -> Red -> Black (High)
        self.cmap = cm.get_cmap('RdYlGn_r')  # Reversed Red-Yellow-Green
        self.norm = mcolors.Normalize(vmin=0.0, vmax=10.0)  # Traffic range 0-10

    def _build_networkx_graph(self):
        visited = set()
        queue = deque([self.root_node])
        while queue:
            node = queue.popleft()
            if node in visited: continue
            visited.add(node)
            self.G.add_node(node.name)
            for edge in node.connected_nodes:
                if edge.to_node:
                    self.G.add_edge(node.name, edge.to_node.name, weight=edge.weight)
                    queue.append(edge.to_node)

        # Use Kamada-Kawai layout for distinct districts
        self.pos = nx.kamada_kawai_layout(self.G)

    def update_plot(self, traffic_manager: TrafficManager, ax):
        ax.clear()

        edge_colors = []
        edge_widths = []

        # 1. CALCULATE EDGE COLORS BASED ON TRAFFIC
        for u, v in self.G.edges():
            u_node = find_node_by_name(self.root_node, u)
            v_node = find_node_by_name(self.root_node, v)

            traffic = 0.0
            # Find the specific edge traffic data
            if u_node and v_node:
                for e in u_node.connected_nodes:
                    if e.to_node == v_node:
                        traffic = e.quality.traffic
                        break

            # Map traffic (0-10) to Color (Green-Red)
            # We use a base traffic of ~3.0 as "Green".
            # Anything below 3 is super-green. Above 9 is super-red.
            color_val = self.cmap(self.norm(traffic))
            edge_colors.append(color_val)

            # Thicker lines for heavier traffic
            width = 1.0 + (traffic / 2.0)
            edge_widths.append(width)

        # 2. DRAW GRAPH
        # Nodes
        nx.draw_networkx_nodes(self.G, self.pos, ax=ax, node_size=120, node_color='#4A90E2', alpha=0.9)

        # Labels (Only show major hubs to keep it clean)
        labels = {n: n if any(x in n for x in ["Hub", "Center", "Airport", "Station"]) else "" for n in self.G.nodes()}
        nx.draw_networkx_labels(self.G, self.pos, ax=ax, labels=labels, font_size=7, font_weight='bold',
                                font_color='#333333')

        # Edges (With Traffic Colors)
        nx.draw_networkx_edges(self.G, self.pos, ax=ax, edge_color=edge_colors, width=edge_widths, arrows=False,
                               alpha=0.8)

        # 3. DRAW USERS (Black Dots)
        user_x, user_y = [], []
        for user in traffic_manager.get_users():
            if user.is_active and len(user.current_route) > 1:
                edge_pair = user.get_current_edge()
                if edge_pair:
                    u_name, v_name = edge_pair[0].name, edge_pair[1].name
                    if u_name in self.pos and v_name in self.pos:
                        start, end = self.pos[u_name], self.pos[v_name]
                        # Linear interpolation
                        cur_x = start[0] + (end[0] - start[0]) * user.progress_on_edge
                        cur_y = start[1] + (end[1] - start[1]) * user.progress_on_edge
                        user_x.append(cur_x)
                        user_y.append(cur_y)

        if user_x:
            ax.scatter(user_x, user_y, c='black', s=10, zorder=5, label='Commuters')

        # Title & Stats
        active_count = sum(1 for u in traffic_manager.users if u.is_active)
        ax.set_title(
            f"Real-Time Traffic Heatmap\nTime: {traffic_manager.simulation_time:.1f}s | Active Cars: {active_count}",
            fontsize=12)
        ax.axis('off')


# ============ MAIN ============

def main():
    graph_root = create_mock_graph()
    traffic_manager = TrafficManager(graph_root)
    visualizer = GraphVisualizer(graph_root)

    # Collect all nodes for random routing
    all_nodes = []
    visited = set()
    queue = deque([graph_root])
    while queue:
        n = queue.popleft()
        if n not in visited:
            visited.add(n)
            all_nodes.append(n)
            for e in n.connected_nodes:
                if e.to_node: queue.append(e.to_node)

    # Seed initial traffic
    for _ in range(50):
        start, end = random.sample(all_nodes, 2)
        traffic_manager.create_user(start, end)

    # Setup Plot
    fig, ax = plt.subplots(figsize=(12, 10))

    # Add Colorbar for Legend
    sm = plt.cm.ScalarMappable(cmap=visualizer.cmap, norm=visualizer.norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation='horizontal', fraction=0.046, pad=0.04)
    cbar.set_label('Traffic Intensity (Green=Free Flow, Red=Congested)', fontsize=10)

    def update(frame):
        # Speed up simulation: Run 4 logic steps per 1 visual frame
        for _ in range(4):
            traffic_manager.simulate_time_step(time_step=0.1)

            # Constantly inject new cars to create traffic waves
            if random.random() < 0.3:
                s, e = random.sample(all_nodes, 2)
                traffic_manager.create_user(s, e)

        visualizer.update_plot(traffic_manager, ax)

    ani = FuncAnimation(fig, update, interval=50)  # 20 FPS
    plt.show()


if __name__ == "__main__":
    main()