
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Arc

st.set_page_config(
    page_title="中點法物體運動模擬",
    layout="wide"
)

st.title("中點法：物體運動與軌跡模擬")
st.write("使用顯式中點法計算物體運動，並與解析解進行比較。")


def derivative(t, Y, g, k):
    x, y, vx, vy = Y
    return np.array([
        vx,
        vy,
        -k * vx,
        -g - k * vy
    ])


def midpoint_method(v0, angle, y0, g, k, h, t_max):
    angle_rad = np.radians(angle)

    vx0 = v0 * np.cos(angle_rad)
    vy0 = v0 * np.sin(angle_rad)

    Y = np.array([0.0, y0, vx0, vy0])

    times = [0.0]
    results = [Y.copy()]

    t = 0.0

    while t < t_max:
        dt = min(h, t_max - t)

        # 顯式中點法計算
        K1 = derivative(t, Y, g, k)
        Y_mid = Y + (dt / 2) * K1
        K2 = derivative(t + dt / 2, Y_mid, g, k)

        Y_next = Y + dt * K2
        t_next = t + dt

        if Y_next[1] <= 0 and t_next > 0:
            alpha = Y[1] / (Y[1] - Y_next[1])
            Y_next = Y + alpha * (Y_next - Y)
            t_next = t + alpha * dt
            Y_next[1] = 0.0

            times.append(t_next)
            results.append(Y_next.copy())
            break

        times.append(t_next)
        results.append(Y_next.copy())

        Y = Y_next
        t = t_next

    return np.array(times), np.array(results)


def analytical_solution(times, v0, angle, y0, g, k):
    angle_rad = np.radians(angle)

    vx0 = v0 * np.cos(angle_rad)
    vy0 = v0 * np.sin(angle_rad)

    if k > 0:
        exp_term = np.exp(-k * times)

        x = vx0 * (1 - exp_term) / k
        y = (
            y0
            + (vy0 + g / k) * (1 - exp_term) / k
            - g * times / k
        )

        vx = vx0 * exp_term
        vy = (vy0 + g / k) * exp_term - g / k

    else:
        x = vx0 * times
        y = y0 + vy0 * times - 0.5 * g * times**2
        vx = np.full_like(times, vx0)
        vy = vy0 - g * times

    return np.column_stack((x, y, vx, vy))


def run_simulation(v0, angle, y0, g, k, h, t_max):
    times, numerical = midpoint_method(
        v0, angle, y0, g, k, h, t_max
    )

    exact = analytical_solution(
        times, v0, angle, y0, g, k
    )

    # 計算數值解與解析解的位置誤差
    error = np.sqrt(
        (numerical[:, 0] - exact[:, 0])**2
        + (numerical[:, 1] - exact[:, 1])**2
    )

    return times, numerical, exact, error


def plot_physics_diagram(v0, angle, y0, g, k, times, numerical):
    angle_rad = np.radians(angle)

    vx0 = v0 * np.cos(angle_rad)
    vy0 = v0 * np.sin(angle_rad)

    fig, ax = plt.subplots(figsize=(10, 5.5))

    ax.plot(
        numerical[:, 0],
        numerical[:, 1],
        linewidth=2,
        label="Projectile Trajectory"
    )

    ax.scatter(
        [0],
        [y0],
        s=100,
        zorder=5,
        label="Projectile"
    )

    vector_scale = max(v0, 1) * 0.35

    ax.annotate(
        "",
        xy=(vx0 * vector_scale / v0,
            y0 + vy0 * vector_scale / v0),
        xytext=(0, y0),
        arrowprops=dict(arrowstyle="->", linewidth=2)
    )

    ax.text(
        vx0 * vector_scale / v0 * 0.55,
        y0 + vy0 * vector_scale / v0 * 0.65,
        r"$v_0$",
        fontsize=13
    )

    ax.annotate(
        "",
        xy=(vx0 * vector_scale / v0, y0),
        xytext=(0, y0),
        arrowprops=dict(arrowstyle="->", linewidth=1.8)
    )

    ax.text(
        vx0 * vector_scale / v0 * 0.55,
        y0 + 0.35,
        r"$v_x$",
        fontsize=12
    )

    ax.annotate(
        "",
        xy=(vx0 * vector_scale / v0,
            y0 + vy0 * vector_scale / v0),
        xytext=(vx0 * vector_scale / v0, y0),
        arrowprops=dict(arrowstyle="->", linewidth=1.8)
    )

    ax.text(
        vx0 * vector_scale / v0 + 0.25,
        y0 + vy0 * vector_scale / v0 * 0.55,
        r"$v_y$",
        fontsize=12
    )

    arc_radius = max(v0 * 0.13, 0.5)

    arc = Arc(
        (0, y0),
        arc_radius * 2,
        arc_radius * 2,
        angle=0,
        theta1=0,
        theta2=angle,
        linewidth=1.5
    )

    ax.add_patch(arc)

    ax.text(
        arc_radius * 0.85,
        y0 + arc_radius * 0.2,
        r"$\theta$",
        fontsize=13
    )

    gravity_index = len(numerical) // 2
    gravity_x = numerical[gravity_index, 0]
    gravity_y = numerical[gravity_index, 1]

    gravity_length = max(
        np.max(numerical[:, 1]) * 0.18,
        1.0
    )

    ax.annotate(
        "",
        xy=(gravity_x, gravity_y - gravity_length),
        xytext=(gravity_x, gravity_y),
        arrowprops=dict(arrowstyle="->", linewidth=2)
    )

    ax.text(
        gravity_x + 0.3,
        gravity_y - gravity_length / 2,
        r"$g$",
        fontsize=13
    )

    x_range = max(np.max(numerical[:, 0]), 1)
    y_range = max(np.max(numerical[:, 1]) - y0, 1)

    ax.set_xlim(
        min(-x_range * 0.08, -1),
        x_range * 1.12
    )

    ax.set_ylim(
        min(-y_range * 0.25, -1),
        max(np.max(numerical[:, 1]) * 1.3, y0 + 1)
    )

    ax.set_xlabel("Horizontal Position x (m)")
    ax.set_ylabel("Vertical Position y (m)")
    ax.set_title("Projectile Motion: Physics Diagram")

    ax.axhline(0, linewidth=0.8)
    ax.axvline(0, linewidth=0.8)

    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="datalim")

    return fig


st.sidebar.header("模擬參數設定")

v0 = st.sidebar.number_input(
    "初始速度 (m/s)",
    min_value=0.1,
    max_value=200.0,
    value=30.0,
    step=1.0
)

angle = st.sidebar.slider(
    "發射角度 (度)",
    min_value=0,
    max_value=90,
    value=45
)

y0 = st.sidebar.number_input(
    "初始高度 (m)",
    min_value=0.0,
    max_value=500.0,
    value=0.0,
    step=1.0
)

g = st.sidebar.number_input(
    "重力加速度 (m/s²)",
    min_value=0.1,
    max_value=30.0,
    value=9.81,
    step=0.01
)

k = st.sidebar.number_input(
    "空氣阻力係數 (1/s)",
    min_value=0.0,
    max_value=5.0,
    value=0.3,
    step=0.05
)

h = st.sidebar.number_input(
    "計算步長 h (s)",
    min_value=0.001,
    max_value=2.0,
    value=0.4,
    step=0.01,
    format="%.3f"
)

t_max = st.sidebar.number_input(
    "最大模擬時間 (s)",
    min_value=0.1,
    max_value=100.0,
    value=10.0,
    step=1.0
)

run = st.sidebar.button("開始模擬", type="primary")


if run:

    times, numerical, exact, error = run_simulation(
        v0, angle, y0, g, k, h, t_max
    )

    st.header("一、物理情境示意圖")

    fig0 = plot_physics_diagram(
        v0, angle, y0, g, k, times, numerical
    )

    st.pyplot(fig0)
    plt.close(fig0)

    st.caption(
        "示意圖顯示初始速度、水平與垂直速度分量、"
        "發射角度及重力方向。"
    )

    st.divider()

    st.header("二、模擬結果")

    col1, col2, col3 = st.columns(3)

    col1.metric("飛行時間", f"{times[-1]:.4f} s")
    col2.metric("最高高度", f"{np.max(numerical[:, 1]):.4f} m")
    col3.metric("最大位置誤差", f"{np.max(error):.6f} m")

    st.divider()

    st.subheader("三、物體運動軌跡比較")

    fig1, ax1 = plt.subplots(figsize=(9, 5))

    ax1.plot(
        numerical[:, 0],
        numerical[:, 1],
        "o-",
        markersize=3,
        label="Midpoint Method"
    )

    ax1.plot(
        exact[:, 0],
        exact[:, 1],
        "--",
        linewidth=2,
        label="Analytical Solution"
    )

    ax1.set_xlabel("Horizontal Position (m)")
    ax1.set_ylabel("Vertical Position (m)")
    ax1.set_title("Trajectory Comparison")
    ax1.legend()
    ax1.grid(True)

    st.pyplot(fig1)
    plt.close(fig1)

    st.divider()

    st.subheader("四、位置誤差分析")

    fig2, ax2 = plt.subplots(figsize=(9, 5))

    ax2.plot(
        times,
        error,
        "o-",
        markersize=3,
        label="Position Error"
    )

    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Position Error (m)")
    ax2.set_title("Position Error vs Time")
    ax2.legend()
    ax2.grid(True)

    st.pyplot(fig2)
    plt.close(fig2)

    st.divider()

    st.subheader("五、不同步長的誤差比較")

    step_sizes = [h, h / 2, h / 4, h / 8]
    error_values = []

    for step in step_sizes:
        _, _, _, err_temp = run_simulation(
            v0, angle, y0, g, k, step, t_max
        )

        error_values.append(np.max(err_temp))

    error_values = np.array(error_values)

    fig3, ax3 = plt.subplots(figsize=(9, 5))

    ax3.plot(
        step_sizes,
        error_values,
        "o-",
        linewidth=2,
        markersize=7,
        label="Maximum Position Error"
    )

    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xlabel("Step Size h (s)")
    ax3.set_ylabel("Maximum Position Error (m)")
    ax3.set_title("Step Size vs Maximum Position Error")
    ax3.legend()
    ax3.grid(True, which="both")

    st.pyplot(fig3)
    plt.close(fig3)

    error_table = pd.DataFrame({
        "步長 h (s)": step_sizes,
        "最大位置誤差 (m)": error_values
    })

    st.dataframe(
        error_table.style.format({
            "步長 h (s)": "{:.5f}",
            "最大位置誤差 (m)": "{:.8f}"
        }),
        use_container_width=True
    )

    st.divider()

    st.subheader("六、速度變化分析")

    fig4, ax4 = plt.subplots(figsize=(9, 5))

    ax4.plot(
        times,
        numerical[:, 2],
        label="Horizontal Velocity"
    )

    ax4.plot(
        times,
        numerical[:, 3],
        label="Vertical Velocity"
    )

    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("Velocity (m/s)")
    ax4.set_title("Velocity vs Time")
    ax4.legend()
    ax4.grid(True)

    st.pyplot(fig4)
    plt.close(fig4)

    st.divider()

    st.subheader("七、數值結果資料")

    result_table = pd.DataFrame({
        "時間 (s)": times,
        "中點法 X (m)": numerical[:, 0],
        "中點法 Y (m)": numerical[:, 1],
        "解析解 X (m)": exact[:, 0],
        "解析解 Y (m)": exact[:, 1],
        "位置誤差 (m)": error
    })

    st.dataframe(
        result_table.style.format("{:.6f}"),
        use_container_width=True
    )

else:
    st.info("請在左側設定模擬參數，再按下「開始模擬」。")

    st.markdown("""
    ### 程式功能

    1. 顯示物體拋射物理情境。
    2. 使用顯式中點法計算物體運動。
    3. 使用解析解進行數值驗證。
    4. 比較兩種方法的運動軌跡。
    5. 分析位置誤差及步長影響。
    6. 顯示速度變化與計算結果。
    """)
