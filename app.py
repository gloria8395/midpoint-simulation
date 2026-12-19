
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


st.set_page_config(
    page_title="中點法",
    layout="wide"
)

st.title("顯式中點法：物體運動與軌跡模擬")
st.caption("以線性空氣阻力模型，比較顯式中點法與解析解的計算差異")


def acceleration(vx, vy, g, k):
    return np.array([-k * vx, -g - k * vy], dtype=float)


def derivative(state, g, k):
    x, y, vx, vy = state
    return np.array([
        vx,
        vy,
        -k * vx,
        -g - k * vy
    ], dtype=float)


def midpoint_method(v0, angle, y0, g, k, h, t_max, target_y):
    angle_rad = np.radians(angle)

    state = np.array([
        0.0,
        y0,
        v0 * np.cos(angle_rad),
        v0 * np.sin(angle_rad)
    ], dtype=float)

    times = [0.0]
    states = [state.copy()]

    t = 0.0

    while t < t_max:
        step = min(h, t_max - t)

        k1 = derivative(state, g, k)
        midpoint_state = state + (step / 2) * k1
        k2 = derivative(midpoint_state, g, k)

        next_state = state + step * k2
        next_t = t + step

        if next_state[1] <= target_y and next_state[3] < 0:
            ratio = (state[1] - target_y) / (
                state[1] - next_state[1]
            )
            ratio = np.clip(ratio, 0, 1)

            end_state = state + ratio * (next_state - state)
            end_state[1] = target_y
            end_t = t + ratio * step

            times.append(end_t)
            states.append(end_state)
            break

        times.append(next_t)
        states.append(next_state)

        state = next_state
        t = next_t

    return np.array(times), np.array(states)


def analytical_solution(t, v0, angle, y0, g, k):
    angle_rad = np.radians(angle)
    vx0 = v0 * np.cos(angle_rad)
    vy0 = v0 * np.sin(angle_rad)

    t = np.asarray(t, dtype=float)

    if abs(k) < 1e-12:
        x = vx0 * t
        y = y0 + vy0 * t - 0.5 * g * t**2
        vx = np.full_like(t, vx0)
        vy = vy0 - g * t
    else:
        exp_term = np.exp(-k * t)

        x = vx0 * (1 - exp_term) / k
        y = (
            y0
            + (vy0 + g / k) * (1 - exp_term) / k
            - g * t / k
        )
        vx = vx0 * exp_term
        vy = (vy0 + g / k) * exp_term - g / k

    return np.column_stack((x, y, vx, vy))


def find_apex_time(v0, angle, g, k):
    vy0 = v0 * np.sin(np.radians(angle))

    if abs(k) < 1e-12:
        return vy0 / g if vy0 > 0 else 0.0

    ratio = g / (g + k * vy0)

    if ratio <= 0 or ratio >= 1:
        return 0.0

    return -np.log(ratio) / k


def find_endpoint_time(v0, angle, y0, g, k, target_y, t_max):
    t_apex = find_apex_time(v0, angle, g, k)

    if t_apex >= t_max:
        return None

    scan_times = np.linspace(t_apex, t_max, 20000)
    scan_states = analytical_solution(
        scan_times, v0, angle, y0, g, k
    )

    heights = scan_states[:, 1] - target_y

    for i in range(1, len(scan_times)):
        if heights[i - 1] >= 0 and heights[i] <= 0:
            y1 = heights[i - 1]
            y2 = heights[i]

            ratio = y1 / (y1 - y2)
            return (
                scan_times[i - 1]
                + ratio * (scan_times[i] - scan_times[i - 1])
            )

    return None


def interpolate_crossing_time(times, states):
    for i in range(1, len(times)):
        if states[i - 1, 3] >= 0 and states[i, 3] <= 0:
            denominator = states[i - 1, 3] - states[i, 3]

            if abs(denominator) < 1e-12:
                return times[i]

            ratio = states[i - 1, 3] / denominator
            return times[i - 1] + ratio * (
                times[i] - times[i - 1]
            )

    return None


def calculate_error(times, numerical, v0, angle, y0, g, k):
    exact = analytical_solution(
        times, v0, angle, y0, g, k
    )

    position_error = np.sqrt(
        (numerical[:, 0] - exact[:, 0])**2
        + (numerical[:, 1] - exact[:, 1])**2
    )

    velocity_error = np.sqrt(
        (numerical[:, 2] - exact[:, 2])**2
        + (numerical[:, 3] - exact[:, 3])**2
    )

    return {
        "position_error": position_error,
        "velocity_error": velocity_error,
        "max_position_error": np.max(position_error),
        "rmse_position": np.sqrt(np.mean(position_error**2)),
        "final_position_error": position_error[-1],
        "max_velocity_error": np.max(velocity_error),
        "rmse_velocity": np.sqrt(np.mean(velocity_error**2))
    }


def plot_physics_diagram(
    v0, angle, y0, g, k, target_y,
    times, numerical, t_apex, t_endpoint
):
    fig, ax = plt.subplots(figsize=(10, 5.5))

    angle_rad = np.radians(angle)
    vx0 = v0 * np.cos(angle_rad)
    vy0 = v0 * np.sin(angle_rad)

    plot_end = times[-1]
    dense_t = np.linspace(0, plot_end, 500)
    exact = analytical_solution(
        dense_t, v0, angle, y0, g, k
    )

    ax.plot(
        exact[:, 0], exact[:, 1],
        color="royalblue", linewidth=2,
        label="解析解軌跡"
    )

    ax.plot(
        numerical[:, 0], numerical[:, 1],
        "--", color="darkorange", linewidth=1.5,
        label="中點法軌跡"
    )

    ax.scatter(
        [0], [y0], color="black", s=55,
        zorder=5, label="初始位置"
    )

    ax.axhline(
        target_y, color="gray",
        linestyle=":", linewidth=1.2,
        label=f"終點高度 y = {target_y:.2f} m"
    )

    vector_scale = max(v0, 1) * 0.18
    origin = (0, y0)

    def draw_arrow(start, dx, dy, color, label, offset=(0, 0)):
        ax.annotate(
            "",
            xy=(start[0] + dx, start[1] + dy),
            xytext=start,
            arrowprops=dict(
                arrowstyle="-|>",
                color=color,
                linewidth=2,
                mutation_scale=14
            )
        )
        ax.text(
            start[0] + dx + offset[0],
            start[1] + dy + offset[1],
            label,
            color=color,
            fontsize=10,
            weight="bold"
        )

    draw_arrow(
        origin,
        vx0 * vector_scale / max(v0, 1e-12),
        vy0 * vector_scale / max(v0, 1e-12),
        "red", r"$v_0$", (0.03, 0.03)
    )

    draw_arrow(
        origin,
        vx0 * vector_scale / max(v0, 1e-12),
        0,
        "green", r"$v_{x0}$", (0.02, -0.12)
    )

    draw_arrow(
        origin,
        0,
        vy0 * vector_scale / max(v0, 1e-12),
        "purple", r"$v_{y0}$", (0.03, 0.02)
    )

    draw_arrow(
        origin,
        0,
        -vector_scale * 0.65,
        "black", r"$g$", (0.05, -0.02)
    )

    if len(numerical) > 2 and k > 0:
        drag_index = len(numerical) // 2
        drag_state = numerical[drag_index]

        drag_vx = drag_state[2]
        drag_vy = drag_state[3]
        speed = np.hypot(drag_vx, drag_vy)

        if speed > 1e-8:
            drag_length = vector_scale * 0.55
            drag_dx = -drag_vx / speed * drag_length
            drag_dy = -drag_vy / speed * drag_length

            drag_origin = (drag_state[0], drag_state[1])

            draw_arrow(
                drag_origin,
                drag_dx,
                drag_dy,
                "darkcyan",
                "空氣阻力",
                (0.05, 0.05)
            )

            ax.scatter(
                [drag_state[0]], [drag_state[1]],
                color="black", s=35, zorder=5
            )

    if t_apex is not None and t_apex <= plot_end:
        apex_state = analytical_solution(
            np.array([t_apex]), v0, angle, y0, g, k
        )[0]

        ax.scatter(
            [apex_state[0]], [apex_state[1]],
            color="purple", s=45, zorder=5
        )
        ax.annotate(
            f"最高點\n t = {t_apex:.3f} s",
            xy=(apex_state[0], apex_state[1]),
            xytext=(10, 12),
            textcoords="offset points",
            fontsize=9
        )

    if t_endpoint is not None and t_endpoint <= plot_end:
        endpoint_state = analytical_solution(
            np.array([t_endpoint]), v0, angle, y0, g, k
        )[0]

        ax.scatter(
            [endpoint_state[0]], [target_y],
            color="crimson", s=45, zorder=5
        )
        ax.annotate(
            f"終點\n t = {t_endpoint:.3f} s",
            xy=(endpoint_state[0], target_y),
            xytext=(10, -25),
            textcoords="offset points",
            fontsize=9
        )

    ax.set_xlabel("水平位置 x (m)")
    ax.set_ylabel("垂直位置 y (m)")
    ax.set_title("物體運動物理情境示意圖")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()

    return fig


def plot_trajectory_comparison(
    times, numerical, v0, angle, y0, g, k
):
    fig, ax = plt.subplots(figsize=(9, 5))

    dense_t = np.linspace(0, times[-1], 1000)
    exact = analytical_solution(
        dense_t, v0, angle, y0, g, k
    )

    ax.plot(
        exact[:, 0], exact[:, 1],
        color="royalblue", linewidth=2.5,
        label="解析解"
    )

    ax.plot(
        numerical[:, 0], numerical[:, 1],
        "o--", color="darkorange",
        markersize=3, linewidth=1.3,
        label="顯式中點法"
    )

    if abs(k) < 1e-12:
        equation = (
            r"$y=y_0+x\tan\theta"
            r"-\frac{gx^2}{2v_0^2\cos^2\theta}$"
        )
    else:
        equation = (
            r"$x=\frac{v_{x0}}{k}(1-e^{-kt})$"
            "\n"
            r"$y=y_0+\frac{v_{y0}+g/k}{k}"
            r"(1-e^{-kt})-\frac{gt}{k}$"
        )

    ax.text(
        0.02, 0.97, equation,
        transform=ax.transAxes,
        va="top", ha="left",
        fontsize=11,
        bbox=dict(
            boxstyle="round",
            facecolor="white",
            alpha=0.85
        )
    )

    ax.set_xlabel("水平位置 x (m)")
    ax.set_ylabel("垂直位置 y (m)")
    ax.set_title("物體運動軌跡比較：中點法與解析解")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()

    return fig


def plot_error(times, error):
    fig, ax = plt.subplots(figsize=(9, 4.5))

    ax.plot(
        times,
        error["position_error"],
        color="crimson",
        linewidth=1.8,
        label="位置誤差"
    )

    ax.set_xlabel("時間 (s)")
    ax.set_ylabel("位置誤差 (m)")
    ax.set_title("中點法與解析解的位置誤差")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()

    return fig


def run_convergence(
    h, v0, angle, y0, g, k, t_max, target_y
):
    step_sizes = sorted(set([
        max(h / 4, 0.001),
        max(h / 2, 0.001),
        h,
        min(h * 2, 2.0),
        min(h * 4, 2.0)
    ]))

    rows = []

    for step_size in step_sizes:
        t, numerical = midpoint_method(
            v0, angle, y0, g, k,
            step_size, t_max, target_y
        )

        error = calculate_error(
            t, numerical, v0, angle, y0, g, k
        )

        rows.append({
            "步長 h (s)": step_size,
            "最大位置誤差 (m)": error["max_position_error"],
            "位置 RMSE (m)": error["rmse_position"],
            "最大速度誤差 (m/s)": error["max_velocity_error"]
        })

    return pd.DataFrame(rows)


with st.sidebar:
    st.header("模擬參數")

    v0 = st.number_input(
        "初始速度 v₀ (m/s)",
        min_value=0.1, max_value=200.0,
        value=7.5, step=0.5
    )

    angle = st.number_input(
        "發射角度 θ (度)",
        min_value=0.0, max_value=90.0,
        value=50.0, step=1.0
    )

    y0 = st.number_input(
        "初始高度 y₀ (m)",
        min_value=0.0, max_value=100.0,
        value=2.0, step=0.1
    )

    target_y = st.number_input(
        "終點高度 (m)",
        min_value=0.0, max_value=100.0,
        value=0.0, step=0.1
    )

    g = st.number_input(
        "重力加速度 g (m/s²)",
        min_value=0.01, max_value=30.0,
        value=9.81, step=0.01
    )

    k = st.number_input(
        "空氣阻力係數 k (1/s)",
        min_value=0.0, max_value=5.0,
        value=0.05, step=0.01
    )

    h = st.number_input(
        "計算步長 h (s)",
        min_value=0.001, max_value=2.0,
        value=0.4, step=0.01,
        format="%.3f"
    )

    t_max = st.number_input(
        "最大模擬時間 (s)",
        min_value=1.0, max_value=100.0,
        value=10.0, step=1.0
    )


if angle == 90:
    st.warning("發射角度為 90° 時，水平速度為 0，軌跡將呈現垂直運動。")

if target_y >= y0 and angle == 0:
    st.warning("目前參數可能無法形成向上後下降至終點高度的運動。")


times, numerical = midpoint_method(
    v0, angle, y0, g, k, h, t_max, target_y
)

if len(times) < 2:
    st.error("目前參數無法產生有效的模擬資料，請調整初始速度、角度或終點高度。")
    st.stop()


t_apex = find_apex_time(v0, angle, g, k)
t_endpoint = find_endpoint_time(
    v0, angle, y0, g, k, target_y, t_max
)

error = calculate_error(
    times, numerical, v0, angle, y0, g, k
)

exact_at_times = analytical_solution(
    times, v0, angle, y0, g, k
)

result_df = pd.DataFrame({
    "時間 (s)": times,
    "中點法 x (m)": numerical[:, 0],
    "解析解 x (m)": exact_at_times[:, 0],
    "中點法 y (m)": numerical[:, 1],
    "解析解 y (m)": exact_at_times[:, 1],
    "中點法 vx (m/s)": numerical[:, 2],
    "解析解 vx (m/s)": exact_at_times[:, 2],
    "中點法 vy (m/s)": numerical[:, 3],
    "解析解 vy (m/s)": exact_at_times[:, 3],
    "位置誤差 (m)": error["position_error"],
    "速度誤差 (m/s)": error["velocity_error"]
})


st.subheader("物理情境示意圖")

fig = plot_physics_diagram(
    v0, angle, y0, g, k, target_y,
    times, numerical, t_apex, t_endpoint
)
st.pyplot(fig)
plt.close(fig)


st.subheader("重要時間與數值結果")

c1, c2, c3 = st.columns(3)

c1.metric(
    "最高點時間",
    f"{t_apex:.4f} s"
)

c2.metric(
    "終點時間",
    f"{t_endpoint:.4f} s" if t_endpoint is not None else "未到達"
)

c3.metric(
    "模擬計算步數",
    str(len(times) - 1)
)


st.subheader("中點法與解析解的誤差指標")

m1, m2, m3 = st.columns(3)

m1.metric(
    "最大位置誤差",
    f"{error['max_position_error']:.6f} m"
)

m2.metric(
    "位置 RMSE",
    f"{error['rmse_position']:.6f} m"
)

m3.metric(
    "終點位置誤差",
    f"{error['final_position_error']:.6f} m"
)

m4, m5 = st.columns(2)

m4.metric(
    "最大速度誤差",
    f"{error['max_velocity_error']:.6f} m/s"
)

m5.metric(
    "速度 RMSE",
    f"{error['rmse_velocity']:.6f} m/s"
)


st.subheader("物體運動軌跡比較")

fig = plot_trajectory_comparison(
    times, numerical, v0, angle, y0, g, k
)
st.pyplot(fig)
plt.close(fig)


st.subheader("位置誤差變化")

fig = plot_error(times, error)
st.pyplot(fig)
plt.close(fig)


st.subheader("速度變化比較")

fig, ax = plt.subplots(figsize=(9, 4.5))

ax.plot(
    times, numerical[:, 2],
    "--", color="darkorange",
    label="中點法 vx"
)
ax.plot(
    times, exact_at_times[:, 2],
    color="royalblue",
    label="解析解 vx"
)
ax.plot(
    times, numerical[:, 3],
    "--", color="crimson",
    label="中點法 vy"
)
ax.plot(
    times, exact_at_times[:, 3],
    color="green",
    label="解析解 vy"
)

ax.set_xlabel("時間 (s)")
ax.set_ylabel("速度 (m/s)")
ax.set_title("水平與垂直速度比較")
ax.grid(alpha=0.25)
ax.legend()
fig.tight_layout()

st.pyplot(fig)
plt.close(fig)


st.subheader("收斂性分析")

convergence_df = run_convergence(
    h, v0, angle, y0, g, k, t_max, target_y
)

st.dataframe(
    convergence_df,
    use_container_width=True,
    hide_index=True
)

fig, ax = plt.subplots(figsize=(8, 4.5))

ax.loglog(
    convergence_df["步長 h (s)"],
    convergence_df["最大位置誤差 (m)"],
    "o-",
    linewidth=1.8,
    label="最大位置誤差"
)

ax.set_xlabel("步長 h (s)")
ax.set_ylabel("最大位置誤差 (m)")
ax.set_title("步長與最大位置誤差的收斂關係")
ax.grid(True, which="both", alpha=0.25)
ax.legend()
fig.tight_layout()

st.pyplot(fig)
plt.close(fig)


st.subheader("數值結果資料")
st.dataframe(
    result_df,
    use_container_width=True,
    hide_index=True
)


st.subheader("解析解方程式")

if abs(k) < 1e-12:
    st.latex(
        r"x(t)=v_0\cos\theta\cdot t"
    )
    st.latex(
        r"y(t)=y_0+v_0\sin\theta\cdot t-\frac{1}{2}gt^2"
    )
    st.caption("此情況為無空氣阻力的拋體運動解析解。")
else:
    st.latex(
        r"x(t)=\frac{v_0\cos\theta}{k}(1-e^{-kt})"
    )
    st.latex(
        r"y(t)=y_0+\frac{v_0\sin\theta+g/k}{k}"
        r"(1-e^{-kt})-\frac{gt}{k}"
    )
    st.caption("此解析解採用線性空氣阻力模型，阻力與速度成正比且方向相反。")
