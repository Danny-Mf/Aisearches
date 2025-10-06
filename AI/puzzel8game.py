import heapq
from collections import deque

# ----------- Helper functions -----------

GOAL_STATE = (1, 2, 3, 4, 5, 6, 7, 8, 0)

def manhattan_distance(state):
    """Heuristic: sum of Manhattan distances for each tile."""
    distance = 0
    for i, tile in enumerate(state):
        if tile == 0:
            continue
        x, y = divmod(i, 3)
        gx, gy = divmod(tile - 1, 3)
        distance += abs(x - gx) + abs(y - gy)
    return distance

def get_neighbors(state):
    """Generate next possible states by sliding a tile into the empty space."""
    neighbors = []
    i = state.index(0)
    x, y = divmod(i, 3)
    moves = {
        'Up': (x - 1, y),
        'Down': (x + 1, y),
        'Left': (x, y - 1),
        'Right': (x, y + 1)
    }

    for move, (nx, ny) in moves.items():
        if 0 <= nx < 3 and 0 <= ny < 3:
            new_i = nx * 3 + ny
            new_state = list(state)
            new_state[i], new_state[new_i] = new_state[new_i], new_state[i]
            neighbors.append((tuple(new_state), move))
    return neighbors

# ----------- Search Algorithms -----------

def bfs(start):
    """Breadth-First Search"""
    queue = deque([(start, [])])
    visited = set([start])

    while queue:
        state, path = queue.popleft()
        if state == GOAL_STATE:
            return path
        for neighbor, move in get_neighbors(state):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [move]))
    return None


def dfs(start, limit=50):
    """Depth-First Search (with depth limit to avoid infinite recursion)."""
    stack = [(start, [], 0)]
    visited = set()

    while stack:
        state, path, depth = stack.pop()
        if state == GOAL_STATE:
            return path
        if depth >= limit:
            continue
        visited.add(state)
        for neighbor, move in get_neighbors(state):
            if neighbor not in visited:
                stack.append((neighbor, path + [move], depth + 1))
    return None


def ids(start):
    """Iterative Deepening Search"""
    for depth_limit in range(1, 50):
        result = dfs(start, limit=depth_limit)
        if result:
            return result
    return None


def uniform_cost_search(start):
    """Uniform-Cost Search (like Dijkstra’s algorithm)."""
    frontier = [(0, start, [])]
    visited = {}

    while frontier:
        cost, state, path = heapq.heappop(frontier)
        if state == GOAL_STATE:
            return path
        if state in visited and visited[state] <= cost:
            continue
        visited[state] = cost
        for neighbor, move in get_neighbors(state):
            heapq.heappush(frontier, (cost + 1, neighbor, path + [move]))
    return None


def greedy_best_first(start):
    """Greedy Best-First Search using Manhattan heuristic."""
    frontier = [(manhattan_distance(start), start, [])]
    visited = set()

    while frontier:
        _, state, path = heapq.heappop(frontier)
        if state == GOAL_STATE:
            return path
        visited.add(state)
        for neighbor, move in get_neighbors(state):
            if neighbor not in visited:
                heapq.heappush(frontier, (manhattan_distance(neighbor), neighbor, path + [move]))
    return None


def a_star(start):
    """A* Search = g(n) + h(n)"""
    frontier = [(manhattan_distance(start), 0, start, [])]
    visited = {}

    while frontier:
        f, cost, state, path = heapq.heappop(frontier)
        if state == GOAL_STATE:
            return path
        if state in visited and visited[state] <= cost:
            continue
        visited[state] = cost
        for neighbor, move in get_neighbors(state):
            g = cost + 1
            h = manhattan_distance(neighbor)
            heapq.heappush(frontier, (g + h, g, neighbor, path + [move]))
    return None


# ----------- Driver / Main -----------

if __name__ == "__main__":
    start_state = (1, 2, 3, 4, 0, 6, 7, 5, 8)

    print("Choose algorithm:")
    print("1. A* Search")
    print("2. Iterative Deepening Search")
    print("3. Breadth-First Search")
    print("4. Greedy Best-First Search")
    print("5. Uniform-Cost Search")
    print("6. Depth-First Search")

    choice = int(input("Enter choice (1-6): "))

    if choice == 1:
        result = a_star(start_state)
    elif choice == 2:
        result = ids(start_state)
    elif choice == 3:
        result = bfs(start_state)
    elif choice == 4:
        result = greedy_best_first(start_state)
    elif choice == 5:
        result = uniform_cost_search(start_state)
    elif choice == 6:
        result = dfs(start_state)
    else:
        print("Invalid choice")
        exit()

    if result:
        print(f"Solution found in {len(result)} moves:")
        print(" -> ".join(result))
    else:
        print("No solution found.")
