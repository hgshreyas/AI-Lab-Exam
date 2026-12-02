import time
import string
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch


# ---------------------------------------------------------------- GRAPH
def draw_vacuum(history, rows, cols, names):
    """Draw the grid of rooms after every action."""
    n = len(history)
    per_row = min(n, 4)
    nrows = (n + per_row - 1) // per_row
    fig, axs = plt.subplots(nrows, per_row,
                            figsize=(3.2 * per_row, (2.6 * rows / 2 + 0.6) * nrows),
                            squeeze=False)
    flat = [ax for r in axs for ax in r]

    for ax, (pos, status, act, k) in zip(flat, history):
        ax.set_xlim(0, cols); ax.set_ylim(0, rows)
        ax.set_aspect("equal"); ax.axis("off")
        for (r, c), st in status.items():
            y = rows - 1 - r                      # row 0 drawn at the top
            ax.add_patch(Rectangle((c, y), 1, 1,
                                   fc="#fff3d6" if st == "Dirty" else "#e3f3e0",
                                   ec="#333", lw=1.5))
            ax.text(c + .5, y + .93, f"{names[(r, c)]}: {st}", ha="center",
                    va="top", fontsize=7, fontweight="bold")
            if st == "Dirty":
                for dx, dy in [(.25, .2), (.4, .15), (.55, .22), (.7, .17), (.33, .3), (.62, .32)]:
                    ax.plot(c + dx, y + dy, "o", ms=3, color="#8a5a2b")
        r, c = pos
        y = rows - 1 - r
        ax.add_patch(FancyBboxPatch((c + .28, y + .4), .44, .26,
                                    boxstyle="round,pad=0.02", fc="#2f5fb3", ec="k"))
        ax.text(c + .5, y + .53, "robot", ha="center", va="center", fontsize=6, color="w")
        ax.set_title("Start" if k == 0 else f"Step {k}: {act}", fontsize=9)

    for ax in flat[n:]:
        ax.axis("off")
    fig.suptitle(f"Vacuum cleaner world ({rows}x{cols} = {rows * cols} rooms)", fontsize=11)
    plt.tight_layout(); plt.show()


# ---------------------------------------------------------- ENVIRONMENT
class Environment:
    def __init__(self):
        # Sample input guide
        print("SAMPLE INPUT GUIDE")
        print("  Grid size  : rows=1, cols=2  -> 2 rooms (A B)")
        print("               rows=2, cols=2  -> 4 rooms (A B / C D)")
        print("               rows=2, cols=4  -> 8 rooms (A B C D / E F G H)")
        print("  Room status: type Clean or Dirty for each room")
        print("  Start pos  : type a room letter, e.g. A")
        print("-" * 40)

        # Grid size
        while True:
            try:
                self.rows = int(input("Enter number of rows (1/2/...): "))
                self.cols = int(input("Enter number of columns (2/4/...): "))
                if self.rows >= 1 and self.cols >= 1 and self.rows * self.cols >= 2:
                    break
            except ValueError:
                pass
            print("Invalid input! Need at least 2 rooms in total.")

        # Room names A, B, C ... left-to-right, top-to-bottom
        letters = string.ascii_uppercase
        self.names = {}
        self.by_name = {}
        i = 0
        for r in range(self.rows):
            for c in range(self.cols):
                self.names[(r, c)] = letters[i]
                self.by_name[letters[i]] = (r, c)
                i += 1

        # Show the layout so the user knows which letter is where
        print("\nRoom layout:")
        for r in range(self.rows):
            print("  " + " | ".join(self.names[(r, c)] for c in range(self.cols)))
        print("-" * 40)

        # Status of every room
        self.locations = {}
        for pos in self.names:
            while True:
                s = input(f"Enter status of Location {self.names[pos]} (Clean/Dirty): ").strip().capitalize()
                if s in ("Clean", "Dirty"):
                    self.locations[pos] = s
                    break
                print("Invalid input! Enter Clean or Dirty.")

        # Initial position
        while True:
            p = input(f"Enter initial vacuum cleaner position ({'/'.join(self.by_name)}): ").strip().upper()
            if p in self.by_name:
                self.agent_location = self.by_name[p]
                break
            print("Invalid input!")

        self.total_cost = 0

    def get_percept(self):
        return self.agent_location, self.locations[self.agent_location]

    def execute_action(self, action):
        r, c = self.agent_location
        print(f"Agent is at Location {self.names[(r, c)]} | "
              f"Status: {self.locations[(r, c)]} | Action taken: {action}")

        if action == "Suck":
            self.locations[(r, c)] = "Clean"; self.total_cost += 1
        elif action == "Left" and c > 0:
            self.agent_location = (r, c - 1); self.total_cost += 1
        elif action == "Right" and c < self.cols - 1:
            self.agent_location = (r, c + 1); self.total_cost += 1
        elif action == "Up" and r > 0:
            self.agent_location = (r - 1, c); self.total_cost += 1
        elif action == "Down" and r < self.rows - 1:
            self.agent_location = (r + 1, c); self.total_cost += 1
        # NoOp (or a move into a wall) costs nothing

    def are_all_locations_clean(self):
        return all(s == "Clean" for s in self.locations.values())

    def state_snapshot(self):
        return dict(self.locations)


# ---------------------------------------------------------------- AGENT
class ModelBasedVacuumAgent:
    """
    With more than 2 rooms a memoryless reflex agent cannot cover the
    grid, so the agent keeps a small internal model: the rooms it has
    already visited. Rule: Dirty -> Suck, else walk to the nearest
    unvisited room.
    """
    def __init__(self, rows, cols):
        self.rows, self.cols = rows, cols
        self.visited = set()

    def program(self, percept):
        (r, c), status = percept
        self.visited.add((r, c))

        if status == "Dirty":
            return "Suck"

        unvisited = [(i, j) for i in range(self.rows) for j in range(self.cols)
                     if (i, j) not in self.visited]
        if not unvisited:
            return "NoOp"

        tr, tc = min(unvisited, key=lambda p: abs(p[0] - r) + abs(p[1] - c))
        if tc > c: return "Right"
        if tc < c: return "Left"
        if tr > r: return "Down"
        return "Up"


# ----------------------------------------------------------- SIMULATION
if __name__ == "__main__":
    print("Name: H G Shreyas")
    print("USN: 1BM24CS108")
    print("-" * 40)

    env = Environment()
    agent = ModelBasedVacuumAgent(env.rows, env.cols)

    named = {env.names[p]: s for p, s in env.locations.items()}
    print("\nInitial Environment State:", named)
    print(f"Vacuum starting at location: {env.names[env.agent_location]}")
    print("-" * 40)

    steps = 0
    max_steps = env.rows * env.cols * 4
    history = [(env.agent_location, env.state_snapshot(), "start", 0)]

    while steps < max_steps:
        if env.are_all_locations_clean():
            print("All locations are clean! Stopping agent.")
            break

        action = agent.program(env.get_percept())
        env.execute_action(action)
        history.append((env.agent_location, env.state_snapshot(), action, len(history)))

        steps += 1
        time.sleep(0.3)

    print("-" * 40)
    print("Final Environment State:", {env.names[p]: s for p, s in env.locations.items()})
    print(f"Final Vacuum Position: {env.names[env.agent_location]}")
    print(f"FINAL PERFORMANCE SCORE -> Total Cost Incurred: {env.total_cost} points")

    draw_vacuum(history, env.rows, env.cols, env.names)
