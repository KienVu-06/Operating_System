import copy
import os
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from data.generator         import generate_processes, generate_training_data
from core.engine            import SimulatorEngine
from allocators.baseline    import BaselineAllocator
from allocators.ai_allocator import AIAllocator
from ml.quantum_model       import QuantumPredictor
from ml.page_classifier     import PageFeaturePredictor
from monitor.performance    import PerformanceMonitor, Metrics

import train_page_model

N_PROCESSES  = 50
TOTAL_FRAMES = 48   # ~45% of estimated working set → meaningful eviction pressure


def train_models():
    print("\n>>> Preparing ML models...")

    q_model = QuantumPredictor()
    q_model.train(generate_training_data(n_processes=800))

    if not os.path.exists("models/page_classifier_weights.pth"):
        print("  [INFO] Training Feature Page Model offline...")
        train_page_model.train_page_model()

    p_model = PageFeaturePredictor(input_dim=7)
    p_model.load("models/page_classifier_weights.pth")
    print("  PageFeaturePredictor : ready")

    return q_model, p_model


def run_simulation(processes, allocator, monitor, label):
    procs  = copy.deepcopy(processes)
    engine = SimulatorEngine(procs, allocator, monitor, total_frames=TOTAL_FRAMES)
    print(f"\n>>> Running {label}...")
    engine.run()
    return engine.ram


def plot(base: Metrics, ai: Metrics, score: float):
    metrics = [
        ("Avg Waiting Time\n(ticks ↓)",       base.avg_waiting_time,       ai.avg_waiting_time),
        ("Avg Turnaround\n(ticks ↓)",          base.avg_turnaround_time,    ai.avg_turnaround_time),
        ("Avg Response Time\n(ticks ↓)",       base.avg_response_time,      ai.avg_response_time),
        ("Context Switches\n(count ↓)",        base.total_context_switches, ai.total_context_switches),
        ("CPU Utilization\n(% ↑)",             base.cpu_utilization,        ai.cpu_utilization),
        ("Throughput\n(jobs/tick ↑)",          base.throughput,             ai.throughput),
        ("Page Fault Rate\n(rate ↓)",          base.page_fault_rate,        ai.page_fault_rate),
        ("Simulation Time\n(ticks ↓)",         base.simulation_time,        ai.simulation_time),
    ]

    fig = plt.figure(figsize=(16, 9))
    fig.suptitle(
        f"IRA-OS Simulation  —  Baseline (RR+LRU) vs AI (RR+MLP)\n"
        f"Composite Score = {score:.4f}  |  "
        f"AI {'outperforms' if score > 1 else 'underperforms'} baseline by "
        f"{abs(score - 1) * 100:.1f}%",
        fontsize=13, fontweight="bold", y=0.98
    )

    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.5, wspace=0.35)
    C_BASE = "#5B8DB8"
    C_AI   = "#E84545"

    for i, (title, bval, aval) in enumerate(metrics):
        ax = fig.add_subplot(gs[i // 4, i % 4])
        bars = ax.bar(["Baseline", "AI"], [bval, aval],
                      color=[C_BASE, C_AI], alpha=0.85, width=0.5,
                      edgecolor="white")
        bars[1].set_edgecolor("#C00000")
        bars[1].set_linewidth(1.5)
        ax.set_title(title, fontsize=9, pad=6)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Baseline", "AI"], fontsize=8)
        for bar, val in zip(bars, [bval, aval]):
            fmt = f"{val:.3f}" if val < 10 else f"{val:.1f}"
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.02,
                    fmt, ha="center", va="bottom", fontsize=8, fontweight="bold")

    if not os.path.exists("outputs"):
        os.makedirs("outputs")
    plt.savefig("outputs/ira_os_comparison.png",
                dpi=150, bbox_inches="tight")
    print("\n[Saved] outputs/ira_os_comparison.png")


def main():
    processes = generate_processes(n=N_PROCESSES, seed=42)
    print(f"Generated {len(processes)} Test processes")

    # Update input_dim to 8 to match the latest architecture
    q_model = QuantumPredictor()
    q_model.train(generate_training_data(n_processes=800))
    if not os.path.exists("models/page_classifier_weights.pth"):
        print("  [INFO] Training Feature Page Model offline...")
        train_page_model.train_page_model()
    p_model = PageFeaturePredictor(input_dim=8)
    p_model.load("models/page_classifier_weights.pth")
    print("  PageFeaturePredictor : ready\n")

    frame_sizes = [36, 48, 60]
    scores = []

    for f_size in frame_sizes:
        print(f"\n============================================")
        print(f"  EVALUATING FRAMES = {f_size}")
        print(f"============================================")
        
        # Baseline
        b_monitor  = PerformanceMonitor(label="Baseline  (RR + LRU)")
        engine_b   = SimulatorEngine(copy.deepcopy(processes), BaselineAllocator(), b_monitor, total_frames=f_size)
        engine_b.run()
        b_metrics  = b_monitor.compute(engine_b.ram)
        b_monitor.print_metrics(b_metrics)

        # AI
        a_monitor  = PerformanceMonitor(label="AI  (RR + Feature MLP Hybrid)")
        a_alloc    = AIAllocator(q_model, p_model, a_monitor)
        engine_a   = SimulatorEngine(copy.deepcopy(processes), a_alloc, a_monitor, total_frames=f_size)
        engine_a.run()
        a_metrics  = a_monitor.compute(engine_a.ram)
        a_monitor.print_metrics(a_metrics)

        # Score
        score = PerformanceMonitor.composite_score(b_metrics, a_metrics)
        scores.append(score)
        faster = "Baseline" if b_metrics.simulation_time < a_metrics.simulation_time else "AI"
        diff   = abs(b_metrics.simulation_time - a_metrics.simulation_time)
        print(f"\n{'='*44}")
        print(f"  Frames {f_size} | Composite Score  : {score:.4f}")
        print(f"  AI improvement   : {(score - 1) * 100:+.2f}%")
        print(f"  Faster system    : {faster} (by {diff} ticks)")
        print(f"{'='*44}\n")

    avg_score = sum(scores) / len(scores)
    print(f"\n>>> FINAL AVERAGE COMPOSITE SCORE: {avg_score:.4f}")
    print(f">>> AVERAGE AI IMPROVEMENT: {(avg_score - 1) * 100:+.2f}%")

if __name__ == "__main__":
    main()
