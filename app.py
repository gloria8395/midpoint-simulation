
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Arc

st.set_page_config(page_title="中點法物體運動模擬", layout="wide")

st.title("顯式中點法：物體運動與軌跡模擬")
st.caption("以線性空氣阻力模型比較顯式中點法與解析解，並分析數值誤差及收斂性。")


def derivative(state, g, k):
    x, y, vx, vy = state
    return np.array([vx, vy, -k * vx, -g - k * vy], dtype=float)


def analytical_solution(t, v0, angle, y0, g, k):
    t = np.asarray(t, dtype=float)
    theta = np.radians(angle)
    vx0 = v0 * np.cos(theta)
    vy0 = v0 * np.sin(theta)

    if k == 0:
        x = vx0 * t
        y = y0 + vy0 * t - 0.5 * g * t**2
        vx = np.full_like(t, vx0)
        vy = vy0 - g * t
    else:
        e = np.exp(-k * t)
        x = vx0 * (1 - e) / k
        y = y0 + (vy0 + g / k) * (1 - e) / k - g * t / k
        vx = vx0 * e
        vy = (vy0 + g / k) * e - g / k

    return np.column_stack((x, y, vx, vy))


def apex_time(v0, angle, g, k):
    vy0 = v0 * np.sin(np.radians(angle))

    if vy0 <= 0:
        return None
    if k == 0:
        return vy0 / g

    return np.log(1 + k * vy0 / g) / k


def find_descending_crossing(v0, angle, y0, g, k, target_y, t_max):
    if y0 <= target_y:
        return None

    times = np.linspace(0, t_max, 5001)
    states = analytical_solution(times, v0, angle, y0, g, k)
    values = states[:, 1] - target_y

    for i in range(1, len(times)):
        if values[i - 1] >= 0 and values[i] <= 0:
            left, right = times[i - 1], times[i]

            for _ in range(60):
                mid = (left + right) / 2
                y_mid = analytical_solution(
                    np.array([mid]), v0, angle, y0, g, k
                )[0, 1]

                if y_mid > target_y:
                    left = mid
                else:
                    right = mid

            return (left + right) / 2

    return None


def midpoint_method(v0, angle, y0, g, k, h, t_max, target_y):
    theta = np.radians(angle)
    state = np.array([
        0.0,
        y0,
        v0 * np.cos(theta),
        v0 * np.sin(theta)
    ], dtype=float)

    times = [0.0]
    states = [state.copy()]
    t = 0.0
    reached_endpoint = False

    while t < t_max:
        dt = min(h, t_max - t)

        k1 = derivative(state, g, k)
        midpoint_state = state + 0.5 * dt * k1
        k2 = derivative(midpoint_state, g, k)
        next_state = state + dt * k2
        next_t = t + dt

        if state[1] >= target_y and next_state[1] <= target_y:
            fraction = (state[1] - target_y) / (
                state[1] - next_state[1]
            )
            fraction = np.clip(fraction, 0.0, 1.0)
            end_state = state + fraction * (next_state - state)
            end_state[1] = target_y
            end_t = t + fraction * dt

            times.append(end_t)
            states.append(end_state)
            reached_endpoint = True
            break

        times.append(next_t)
        states.append(next_state.copy())
        state = next_state
        t = next_t

        if next_t >= t_max:
            break

    return np.array(times), np.array(states), reached_endpoint


def calculate_errors(times, numerical, v0, angle, y0, g, k):
    exact = analytical_solution(times, v0, angle, y0, g, k)

    position_error = np.sqrt(
        (numerical[:, 0] - exact[:, 0])**2
        + (numerical[:, 1] - exact[:, 1])**2
    )
    velocity_error = np.sqrt(
        (numerical[:, 2] - exact[:, 2])**2
        + (numerical[:, 3] - exact[:, 3])**2
    )

    return exact, position_error, velocity_error


def convergence_analysis(v0, angle, y0, g, k, h, t_max, target_y):
    step_sizes = sorted(
        set([
            max(0.001, min(2.0, h * factor))
            for factor in [4, 2, 1, 0.5, 0.25]
        ]),
        reverse=True
    )

    rows = []
    previous_error = None
    previous_h = None

    for step in step_sizes:
        times, numerical, reached = midpoint_method(
            v0, angle, y0, g, k, step, t_max, target_y
        )
        exact, pos_error, vel_error = calculate_errors(
            times, numerical, v0, angle, y0, g, k
        )

        max_error = np.max(pos_error)
        rmse = np.sqrt(np.mean(pos_error**2))

        if previous_error is not None and max_error > 0:
            order = np.log(previous_error / max_error) / np.log(
                previous_h / step
            )
        else:
            order = np.nan

        rows.append({
            "步長 h (s)": step,
            "最大位置誤差 (m)": max_error,
            "位置 RMSE (m)": rmse,
            "速度 RMSE (m/s)": np.sqrt(np.mean(vel_error**2)),
            "觀察收斂階數": order,
            "是否到達終點": "是" if reached else "否"
        })

        previous_error = max_error
        previous_h = step

    return pd.DataFrame(rows).sort_values("步長 h (s)", ascending=False)


def plot_physics_diagram(v0, angle, y0, g, k, target_y,
                         times, numerical, t_apex, t_endpoint):
    fig, ax = plt.subplots(figsize=(11, 5.5))

    theta = np.radians(angle)
    vx0 = v0 * np.cos(theta)
    vy0 = v0 * np.sin(theta)

    ax.plot(
        numerical[:, 0], numerical[:, 1],
        color="steelblue", linewidth=2, label="模擬軌跡"
    )

    ax.scatter([0], [y0], color="black", s=65, zorder=5)
    ax.annotate("初始位置", (0, y0), xytext=(8, 12),
                textcoords="offset points")

    scale = max(v0, 1) * 0.12
    arrow_style = dict(
        angles="xy", scale_units="xy", scale=1,
        width=0.004, head_width=0.13, head_length=0.18
    )

    ax.quiver(0, y0, vx0 * scale, vy0 * scale,
              color="red", **arrow_style)
    ax.quiver(0, y0, vx0 * scale, 0,
              color="darkgreen", **arrow_style)
    ax.quiver(0, y0, 0, vy0 * scale,
              color="darkorange", **arrow_style)

    ax.text(vx0 * scale, y0 + vy0 * scale, r"$v_0$",
            color="red", fontsize=11)
    ax.text(vx0 * scale, y0 + 0.08, r"$v_{x0}$",
            color="darkgreen", fontsize=10)
    ax.text(0.08, y0 + vy0 * scale, r"$v_{y0}$",
            color="darkorange", fontsize=10)

    gravity_length = max(v0 * scale * 0.55, 0.45)
    ax.annotate(
        "", xy=(0, y0 - gravity_length), xytext=(0, y0),
        arrowprops=dict(arrowstyle="->", color="purple", lw=2)
    )
    ax.text(0.12, y0 - gravity_length * 0.55, r"$g$",
            color="purple", fontsize=11)

    drag_length = max(v0 * scale * 0.35, 0.3)
    drag_dx = -np.cos(theta) * drag_length
    drag_dy = -np.sin(theta) * drag_length
    ax.annotate(
        "", xy=(drag_dx, y0 + drag_dy), xytext=(0, y0),
        arrowprops=dict(arrowstyle="->", color="brown", lw=2)
    )
    ax.text(drag_dx - 0.15, y0 + drag_dy - 0.12,
            r"$F_d$（與速度方向相反）",
            color="brown", fontsize=9)

    ax.axhline(target_y, color="gray", linestyle="--",
               label=f"終點高度 = {target_y:.2f} m")

    if t_apex is not None:
        apex = analytical_solution(
            np.array([t_apex]), v0, angle, y0, g, k
        )[0]
        ax.scatter(apex[0], apex[1], color="orange", s=55, zorder=5)
        ax.annotate(
            f"最高點\n t = {t_apex:.3f} s",
            (apex[0], apex[1]), xytext=(8, 10),
            textcoords="offset points", fontsize=9
        )

    if t_endpoint is not None:
        endpoint = analytical_solution(
            np.array([t_endpoint]), v0, angle, y0, g, k
        )[0]
        ax.scatter(endpoint[0], target_y, color="green", s=55, zorder=5)
        ax.annotate(
            f"終點時間 = {t_endpoint:.3f} s",
            (endpoint[0], target_y), xytext=(8, -20),
            textcoords="offset points", fontsize=9
        )

    ax.set_xlabel("水平位置 x (m)")
    ax.set_ylabel("垂直位置 y (m)")
    ax.set_title("物體運動物理情境示意圖")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


st.sidebar.header("模擬參數")

v0 = st.sidebar.number_input(
    "初始速度 v₀ (m/s)", min_value=0.1, max_value=200.0,
    value=7.5, step=0.5
)
angle = st.sidebar.slider(
    "發射角度 θ (°)", min_value=1.0, max_value=89.0,
    value=50.0, step=1.0
)
y0 = st.sidebar.number_input(
    "初始高度 y₀ (m)", min_value=0.0, max_value=100.0,
    value=2.0, step=0.1
)
target_y = st.sidebar.number_input(
    "終點高度 (m)", min_value=0.0, max_value=100.0,
    value=0.0, step=0.1
)
g = st.sidebar.number_input(
    "重力加速度 g (m/s²)", min_value=0.01, max_value=30.0,
    value=9.81, step=0.01
)
k = st.sidebar.number_input(
    "線性阻力係數 k (1/s)", min_value=0.0, max_value=5.0,
    value=0.05, step=0.01
)
h = st.sidebar.number_input(
    "計算步長 h (s)", min_value=0.001, max_value=2.0,
    value=0.05, step=0.01, format="%.3f"
)
t_max = st.sidebar.number_input(
    "最大模擬時間 (s)", min_value=0.1, max_value=100.0,
    value=5.0, step=0.5
)

if target_y >= y0:
    st.warning("終點高度必須低於初始高度，才能判斷物體下降通過終點。")
    st.stop()


times, numerical, reached_endpoint = midpoint_method(
    v0, angle, y0, g, k, h, t_max, target_y
)

exact, position_error, velocity_error = calculate_errors(
    times, numerical, v0, angle, y0, g, k
)

t_apex = apex_time(v0, angle, g, k)
t_endpoint = find_descending_crossing(
    v0, angle, y0, g, k, target_y, t_max
)

if t_endpoint is None:
    st.warning("在設定的最大模擬時間內，解析解尚未下降通過終點高度。")
else:
    st.success(f"解析解下降通過終點高度的時間：約 {t_endpoint:.4f} 秒。")

if not reached_endpoint:
    st.info("中點法數值解尚未通過終點高度，計算將持續到最大模擬時間。")


theta = np.radians(angle)
vx0 = v0 * np.cos(theta)
vy0 = v0 * np.sin(theta)

if k == 0:
    equation_x = r"x(t)=v_0\cos\theta\ t"
    equation_y = r"y(t)=y_0+v_0\sin\theta\ t-\frac{1}{2}gt^2"
else:
    equation_x = r"x(t)=\frac{v_0\cos\theta}{k}(1-e^{-kt})"
    equation_y = (
        r"y(t)=y_0+\frac{v_0\sin\theta+g/k}{k}"
        r"(1-e^{-kt})-\frac{gt}{k}"
    )

st.subheader("解析解方程式")
st.latex(equation_x)
st.latex(equation_y)
st.caption("解析解為連續函數；圖形會使用密集時間點繪製，不受數值計算步長 h 影響。")


st.subheader("一、物理情境示意圖")
fig = plot_physics_diagram(
    v0, angle, y0, g, k, target_y,
    times, numerical, t_apex, t_endpoint
)
st.pyplot(fig)
plt.close(fig)

st.subheader("二、中點法與解析解軌跡比較")

plot_end_time = t_endpoint if t_endpoint is not None else t_max
smooth_times = np.linspace(0, plot_end_time, 1000)
smooth_exact = analytical_solution(
    smooth_times, v0, angle, y0, g, k
)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(
    smooth_exact[:, 0], smooth_exact[:, 1],
    color="red", linewidth=2.5,
    label="解析解（連續曲線）"
)
ax.plot(
    numerical[:, 0], numerical[:, 1],
    "o-", color="steelblue", markersize=3,
    linewidth=1.2, label="顯式中點法"
)
ax.axhline(target_y, color="gray", linestyle="--",
           label="終點高度")
ax.set_xlabel("水平位置 x (m)")
ax.set_ylabel("垂直位置 y (m)")
ax.set_title("中點法與解析解的軌跡比較")
ax.grid(alpha=0.3)
ax.legend()
st.pyplot(fig)
plt.close(fig)

st.subheader("三、位置誤差與速度誤差")

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(times, position_error, label="位置誤差 (m)")
ax.set_xlabel("時間 (s)")
ax.set_ylabel("位置誤差 (m)")
ax.set_title("中點法相對解析解的位置誤差")
ax.grid(alpha=0.3)
ax.legend()
st.pyplot(fig)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(times, velocity_error, color="darkorange",
        label="速度誤差 (m/s)")
ax.set_xlabel("時間 (s)")
ax.set_ylabel("速度誤差 (m/s)")
ax.set_title("中點法相對解析解的速度誤差")
ax.grid(alpha=0.3)
ax.legend()
st.pyplot(fig)
plt.close(fig)

st.subheader("四、步長收斂性分析")

convergence_df = convergence_analysis(
    v0, angle, y0, g, k, h, t_max, target_y
)

fig, ax = plt.subplots(figsize=(9, 4))
ax.loglog(
    convergence_df["步長 h (s)"],
    convergence_df["最大位置誤差 (m)"],
    "o-", label="最大位置誤差"
)
ax.set_xlabel("步長 h (s)")
ax.set_ylabel("最大位置誤差 (m)")
ax.set_title("步長與最大位置誤差關係（雙對數圖）")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
st.pyplot(fig)
plt.close(fig)

st.dataframe(
    convergence_df.style.format({
        "步長 h (s)": "{:.4f}",
        "最大位置誤差 (m)": "{:.6e}",
        "位置 RMSE (m)": "{:.6e}",
        "速度 RMSE (m/s)": "{:.6e}",
        "觀察收斂階數": "{:.3f}"
    }),
    use_container_width=True
)

st.subheader("五、速度變化比較")

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(times, numerical[:, 2], label="中點法 vx")
ax.plot(times, exact[:, 2], "--", label="解析解 vx")
ax.plot(times, numerical[:, 3], label="中點法 vy")
ax.plot(times, exact[:, 3], "--", label="解析解 vy")
ax.set_xlabel("時間 (s)")
ax.set_ylabel("速度 (m/s)")
ax.set_title("水平與垂直速度比較")
ax.grid(alpha=0.3)
ax.legend()
st.pyplot(fig)
plt.close(fig)

st.subheader("六、數值結果與誤差指標")

max_position_error = np.max(position_error)
position_rmse = np.sqrt(np.mean(position_error**2))
max_velocity_error = np.max(velocity_error)
velocity_rmse = np.sqrt(np.mean(velocity_error**2))

endpoint_position_error = np.nan
endpoint_velocity_error = np.nan

if reached_endpoint:
    endpoint_exact = analytical_solution(
        np.array([times[-1]]), v0, angle, y0, g, k
    )[0]
    endpoint_position_error = np.linalg.norm(
        numerical[-1, :2] - endpoint_exact[:2]
    )
    endpoint_velocity_error = np.linalg.norm(
        numerical[-1, 2:] - endpoint_exact[2:]
    )

metrics = pd.DataFrame({
    "誤差指標": [
        "最大位置誤差",
        "位置均方根誤差（RMSE）",
        "最大速度誤差",
        "速度均方根誤差（RMSE）",
        "終點位置誤差"
    ],
    "數值": [
        max_position_error,
        position_rmse,
        max_velocity_error,
        velocity_rmse,
        endpoint_position_error
    ],
    "單位": ["m", "m", "m/s", "m/s", "m"]
})

st.dataframe(
    metrics.style.format({"數值": lambda x: "未到達終點" if pd.isna(x) else f"{x:.6e}"}),
    use_container_width=True
)

result_df = pd.DataFrame({
    "時間 (s)": times,
    "中點法 x (m)": numerical[:, 0],
    "解析解 x (m)": exact[:, 0],
    "中點法 y (m)": numerical[:, 1],
    "解析解 y (m)": exact[:, 1],
    "中點法 vx (m/s)": numerical[:, 2],
    "解析解 vx (m/s)": exact[:, 2],
    "中點法 vy (m/s)": numerical[:, 3],
    "解析解 vy (m/s)": exact[:, 3],
    "位置誤差 (m)": position_error,
    "速度誤差 (m/s)": velocity_error
})

st.subheader("七、逐時間點數值資料")
st.dataframe(
    result_df.style.format("{:.6f}"),
    use_container_width=True
)
