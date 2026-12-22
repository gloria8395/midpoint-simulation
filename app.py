import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Arc

st.set_page_config(page_title="中點法物體運動模擬", layout="wide")

st.title("中點法：物體運動與軌跡模擬")
st.write("使用顯式中點法計算物體運動，並以解析解驗證數值結果。")


# 物理模型：dY/dt = A Y + B

def derivative(t, Y, g, k):
    x, y, vx, vy = Y
    return np.array([vx, vy, -k * vx, -g - k * vy], dtype=float)


def analytical_solution(times, v0, angle, y0, g, k):
    times = np.asarray(times, dtype=float)
    angle_rad = np.radians(angle)
    vx0 = v0 * np.cos(angle_rad)
    vy0 = v0 * np.sin(angle_rad)

    if k > 0:
        e = np.exp(-k * times)
        x = vx0 * (1 - e) / k
        y = y0 + (vy0 + g / k) * (1 - e) / k - g * times / k
        vx = vx0 * e
        vy = (vy0 + g / k) * e - g / k
    else:
        x = vx0 * times
        y = y0 + vy0 * times - 0.5 * g * times**2
        vx = np.full_like(times, vx0)
        vy = vy0 - g * times

    return np.column_stack((x, y, vx, vy))


def apex_time(v0, angle, g, k):
    vy0 = v0 * np.sin(np.radians(angle))

    if vy0 <= 0:
        return 0.0

    if k == 0:
        return vy0 / g

    return np.log1p(k * vy0 / g) / k


def find_analytic_end_time(v0, angle, y0, g, k, end_height):
    t_peak = apex_time(v0, angle, g, k)
    peak_y = analytical_solution(
        [t_peak], v0, angle, y0, g, k
    )[0, 1]

    if end_height >= peak_y:
        raise ValueError("終點高度必須低於物體最高點，才能形成下降段終點。")

    if end_height < 0 and y0 < 0:
        raise ValueError("目前模型要求初始高度與終點高度設定合理。")

    low = t_peak
    high = max(t_peak + 1.0, 1.0)

    for _ in range(100):
        y_high = analytical_solution(
            [high], v0, angle, y0, g, k
        )[0, 1]

        if y_high <= end_height:
            break

        high *= 2
    else:
        raise ValueError("無法在合理時間內找到解析解的終點時間。")

    for _ in range(100):
        mid = 0.5 * (low + high)
        y_mid = analytical_solution(
            [mid], v0, angle, y0, g, k
        )[0, 1]

        if y_mid > end_height:
            low = mid
        else:
            high = mid

    return 0.5 * (low + high)


def midpoint_method(v0, angle, y0, g, k, h, t_max, end_height):
    angle_rad = np.radians(angle)

    Y = np.array([
        0.0,
        y0,
        v0 * np.cos(angle_rad),
        v0 * np.sin(angle_rad)
    ])

    times = [0.0]
    results = [Y.copy()]
    t = 0.0

    while t < t_max:
        dt = min(h, t_max - t)

        # 顯式中點法：K1、預測中點、K2，再更新狀態
        K1 = derivative(t, Y, g, k)
        Y_mid = Y + (dt / 2) * K1
        K2 = derivative(t + dt / 2, Y_mid, g, k)

        Y_next = Y + dt * K2
        t_next = t + dt

        if Y[1] > end_height and Y_next[1] <= end_height:
            alpha = (Y[1] - end_height) / (Y[1] - Y_next[1])
            dt_end = alpha * dt

            # 使用顯式中點法精確推進至終點時間 dt_end
            Y_mid_end = Y + (dt_end / 2) * K1
            K2_end = derivative(t + dt_end / 2, Y_mid_end, g, k)
            Y_end = Y + dt_end * K2_end
            t_end = t + dt_end

            times.append(t_end)
            results.append(Y_end.copy())

            return np.array(times), np.array(results), True

        times.append(t_next)
        results.append(Y_next.copy())

        Y = Y_next
        t = t_next

    return np.array(times), np.array(results), False


def run_simulation(v0, angle, y0, g, k, h, t_max, end_height):
    analytic_end = find_analytic_end_time(
        v0, angle, y0, g, k, end_height
    )

    times, numerical, reached_end = midpoint_method(
        v0, angle, y0, g, k, h, t_max, end_height
    )

    exact = analytical_solution(
        times, v0, angle, y0, g, k
    )

    position_error = np.hypot(
        numerical[:, 0] - exact[:, 0],
        numerical[:, 1] - exact[:, 1]
    )

    velocity_error = np.hypot(
        numerical[:, 2] - exact[:, 2],
        numerical[:, 3] - exact[:, 3]
    )

    x_error = np.abs(numerical[:, 0] - exact[:, 0])
    y_error = np.abs(numerical[:, 1] - exact[:, 1])

    reference_position = np.hypot(
        exact[:, 0], exact[:, 1]
    )

    relative_error = np.where(
        reference_position > 1e-10,
        position_error / np.maximum(reference_position, 1e-10),
        np.nan
    )

    return {
        "times": times,
        "numerical": numerical,
        "exact": exact,
        "position_error": position_error,
        "velocity_error": velocity_error,
        "x_error": x_error,
        "y_error": y_error,
        "relative_error": relative_error,
        "analytic_end": analytic_end,
        "reached_end": reached_end,
    }


def interpolate_states(source_times, states, target_times):
    return np.column_stack([
        np.interp(target_times, source_times, states[:, i])
        for i in range(states.shape[1])
    ])


def plot_physics_diagram(v0, angle, y0, g, k, end_height, result):
    times = result["times"]
    numerical = result["numerical"]
    t_end = times[-1]

    t_peak = apex_time(v0, angle, g, k)

    peak_state = analytical_solution(
        [t_peak], v0, angle, y0, g, k
    )[0]

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(
        numerical[:, 0],
        numerical[:, 1],
        linewidth=2.2,
        label="Midpoint Method"
    )

    ax.axhline(
        end_height,
        color="gray",
        linestyle="--",
        linewidth=1,
        label="End Height"
    )

    ax.scatter([0], [y0], s=95, zorder=5, label="Initial Position")

    vector_length = max(v0 * 0.32, 0.8)

    vx0 = v0 * np.cos(np.radians(angle))
    vy0 = v0 * np.sin(np.radians(angle))

    origin = (0, y0)

    ax.annotate(
        "",
        xy=(
            vx0 / v0 * vector_length,
            y0 + vy0 / v0 * vector_length
        ),
        xytext=origin,
        arrowprops=dict(arrowstyle="->", linewidth=2.2)
    )

    ax.text(
        vx0 / v0 * vector_length * 0.58,
        y0 + vy0 / v0 * vector_length * 0.68,
        r"$v_0$",
        fontsize=13
    )

    ax.annotate(
        "",
        xy=(vector_length * np.cos(np.radians(angle)), y0),
        xytext=origin,
        arrowprops=dict(arrowstyle="->", linewidth=1.8)
    )

    ax.text(
        vector_length * np.cos(np.radians(angle)) * 0.55,
        y0 + 0.25,
        r"$v_x$",
        fontsize=12
    )

    ax.annotate(
        "",
        xy=(0, y0 + vector_length * np.sin(np.radians(angle))),
        xytext=origin,
        arrowprops=dict(arrowstyle="->", linewidth=1.8)
    )

    ax.text(
        0.25,
        y0 + vector_length * np.sin(np.radians(angle)) * 0.55,
        r"$v_y$",
        fontsize=12
    )

    arc_radius = max(vector_length * 0.28, 0.35)

    ax.add_patch(
        Arc(
            origin,
            2 * arc_radius,
            2 * arc_radius,
            theta1=0,
            theta2=angle,
            linewidth=1.4
        )
    )

    ax.text(
        arc_radius * 0.95,
        y0 + arc_radius * 0.18,
        r"$\theta$",
        fontsize=12
    )

    gravity_length = max(
        (np.max(numerical[:, 1]) - end_height) * 0.18,
        0.8
    )

    ax.annotate(
        "",
        xy=(0, y0 - gravity_length),
        xytext=origin,
        arrowprops=dict(
            arrowstyle="->",
            linewidth=2,
            color="tab:red"
        )
    )

    ax.text(
        0.25,
        y0 - gravity_length * 0.55,
        r"$g$",
        color="tab:red",
        fontsize=13
    )

    drag_x = 0.0
    drag_y = 0.0

    if k > 0:
        drag_length = vector_length * 0.4
        drag_x = -np.cos(np.radians(angle)) * drag_length
        drag_y = -np.sin(np.radians(angle)) * drag_length

        ax.annotate(
            "",
            xy=(drag_x, y0 + drag_y),
            xytext=origin,
            arrowprops=dict(
                arrowstyle="->",
                linewidth=2,
                color="gold"
            )
        )

        ax.text(
            drag_x,
            y0 + drag_y - max(gravity_length * 0.15, 0.2),
            "Air resistance",
            color="goldenrod",
            fontsize=10,
            ha="right",
            va="top"
        )

    x_max = max(np.max(numerical[:, 0]), 1.0)
    y_max = max(np.max(numerical[:, 1]), y0 + 1.0)

    x_min = min(-vector_length * 0.5, -1.0)
    y_min = min(end_height - gravity_length * 0.5, y0 - gravity_length * 1.2)

    if k > 0:
        x_min = min(x_min, drag_x - vector_length * 0.35)
        y_min = min(y_min, y0 + drag_y - gravity_length * 0.4)

    ax.set_xlim(x_min, x_max * 1.12)
    ax.set_ylim(y_min, y_max * 1.18)

    ax.set_xlabel("Horizontal Position x (m)")
    ax.set_ylabel("Vertical Position y (m)")
    ax.set_title("Projectile Motion: Physics Diagram")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    ax.set_aspect("auto")

    fig.tight_layout()
    return fig


def show_model(g, k):
    st.header("一、物理模型與數學原理")

    st.markdown(
        "物體受到重力與線性空氣阻力作用，"
        "阻力方向與速度方向相反。令阻力係數除以質量為 $k$。"
    )

    st.latex(r"F_d=-bv,\qquad k=\frac{b}{m}")

    st.markdown("狀態向量定義為：")

    st.latex(
        r"Y=\begin{bmatrix}x\\y\\v_x\\v_y\end{bmatrix}"
    )

    st.markdown("其一階微分方程與矩陣形式如下：")

    st.latex(r"\frac{dY}{dt}=AY+B")

    st.latex(
        r"A=\begin{bmatrix}"
        r"0&0&1&0\\"
        r"0&0&0&1\\"
        r"0&0&-k&0\\"
        r"0&0&0&-k"
        r"\end{bmatrix},\quad "
        r"B=\begin{bmatrix}0\\0\\0\\-g\end{bmatrix}"
    )

    st.latex(
        r"\frac{dx}{dt}=v_x,\quad "
        r"\frac{dy}{dt}=v_y,\quad "
        r"\frac{dv_x}{dt}=-kv_x,\quad "
        r"\frac{dv_y}{dt}=-g-kv_y"
    )

    with st.expander("解析解公式", expanded=False):
        st.markdown("當 $k>0$ 時：")

        st.latex(
            r"x(t)=\frac{v_{x0}}{k}(1-e^{-kt})"
        )

        st.latex(
            r"y(t)=y_0+\frac{v_{y0}+g/k}{k}"
            r"(1-e^{-kt})-\frac{gt}{k}"
        )

        st.latex(
            r"v_x(t)=v_{x0}e^{-kt},\quad "
            r"v_y(t)=(v_{y0}+g/k)e^{-kt}-g/k"
        )

        st.markdown("當 $k=0$（無空氣阻力）時：")

        st.latex(
            r"x(t)=v_{x0}t,\quad "
            r"y(t)=y_0+v_{y0}t-\frac{1}{2}gt^2"
        )

        st.latex(
            r"v_x(t)=v_{x0},\quad v_y(t)=v_{y0}-gt"
        )


def show_midpoint_method():
    st.header("二、顯式中點法")

    st.markdown(
        "顯式中點法利用步長起點的斜率估計中點，"
        "再以中點斜率更新下一步狀態。"
    )

    st.latex(r"K_1=f(t_n,Y_n)")
    st.latex(r"Y_{mid}=Y_n+\frac{h}{2}K_1")
    st.latex(r"K_2=f(t_n+\frac{h}{2},Y_{mid})")
    st.latex(r"Y_{n+1}=Y_n+hK_2")

    st.caption(
        "此方法為二階 Runge–Kutta 方法，理論全域誤差階數為 O(h²)。"
    )


def build_iteration_table(v0, angle, y0, g, k, h, count=5):
    Y = np.array([
        0.0,
        y0,
        v0 * np.cos(np.radians(angle)),
        v0 * np.sin(np.radians(angle))
    ])

    t = 0.0
    rows = []

    for n in range(count):
        K1 = derivative(t, Y, g, k)
        Y_mid = Y + h * K1 / 2
        K2 = derivative(t + h / 2, Y_mid, g, k)
        Y_next = Y + h * K2

        rows.append({
            "步數": n + 1,
            "時間 (s)": t + h,
            "中點 x (m)": Y_mid[0],
            "中點 y (m)": Y_mid[1],
            "更新後 x (m)": Y_next[0],
            "更新後 y (m)": Y_next[1],
            "更新後 vx (m/s)": Y_next[2],
            "更新後 vy (m/s)": Y_next[3],
        })

        Y = Y_next
        t += h

    return pd.DataFrame(rows)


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

end_height = st.sidebar.number_input(
    "終點高度 (m)",
    min_value=-100.0,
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
    "空氣阻力係數 k (1/s)",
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
    max_value=200.0,
    value=30.0,
    step=1.0
)

run = st.sidebar.button("開始模擬", type="primary")

page_tabs = st.tabs([
    "一、物理模型",
    "二、顯式中點法",
    "三、物理情境模擬",
    "四、軌跡比較",
    "五、速度與位置",
    "六、誤差分析",
    "七、收斂性分析",
    "八、數值迭代",
    "九、數值結果"
])

with page_tabs[0]:
    show_model(g, k)

with page_tabs[1]:
    show_midpoint_method()

if not run:
    with page_tabs[2]:
        st.subheader("網頁操作流程")
        st.write("1. 在左側設定初始速度、發射角度及初始高度。")
        st.write("2. 設定終點高度、重力加速度、空氣阻力係數與計算步長。")
        st.write("3. 按下左側「開始模擬」，即可查看物理情境、運動軌跡及數值分析結果。")

if run:
    try:
        result = run_simulation(
            v0, angle, y0, g, k, h, t_max, end_height
        )

        times = result["times"]
        numerical = result["numerical"]
        exact = result["exact"]

        position_error = result["position_error"]
        velocity_error = result["velocity_error"]
        analytic_end = result["analytic_end"]

        with page_tabs[2]:
            if not result["reached_end"]:
                st.warning(
                    "目前最大模擬時間不足以抵達設定終點，請增加最大模擬時間。"
                )

            st.header("三、物理情境與運動模擬")

            fig0 = plot_physics_diagram(
                v0, angle, y0, g, k, end_height, result
            )

            st.pyplot(fig0)
            plt.close(fig0)

            st.caption(
                "初速度、水平與垂直速度分量均由初始位置出發；"
                "空氣阻力方向與物體瞬時速度相反。"
            )

            st.subheader("模擬結果摘要")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("中點法飛行時間", f"{times[-1]:.4f} s")
            c2.metric("解析解終點時間", f"{analytic_end:.4f} s")
            c3.metric("最高高度", f"{np.max(numerical[:, 1]):.4f} m")
            c4.metric("最大位置誤差", f"{np.max(position_error):.6e} m")

        with page_tabs[3]:
            st.header("四、物體運動軌跡比較")

            dense_times = np.linspace(0, analytic_end, 1000)

            dense_exact = analytical_solution(
                dense_times, v0, angle, y0, g, k
            )

            fig1, ax1 = plt.subplots(figsize=(9, 5))

            ax1.plot(
                numerical[:, 0],
                numerical[:, 1],
                "o-",
                markersize=3,
                label="Midpoint Method"
            )

            ax1.plot(
                dense_exact[:, 0],
                dense_exact[:, 1],
                "--",
                linewidth=2,
                label="Analytical Solution"
            )

            ax1.axhline(
                end_height,
                color="gray",
                linestyle=":",
                linewidth=1,
                label="End Height"
            )

            ax1.set_xlabel("Horizontal Position x (m)")
            ax1.set_ylabel("Vertical Position y (m)")
            ax1.set_title("Trajectory Comparison")
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            st.pyplot(fig1)
            plt.close(fig1)

        with page_tabs[4]:
            st.header("五、速度與位置隨時間變化")

            sub_tab_v, sub_tab_x, sub_tab_y = st.tabs([
                "v-t 圖",
                "x-t 圖",
                "y-t 圖"
            ])

            with sub_tab_v:
                fig, ax = plt.subplots(figsize=(9, 4.5))

                ax.plot(
                    times,
                    numerical[:, 2],
                    "o-",
                    markersize=3,
                    label="Numerical vx"
                )

                ax.plot(
                    times,
                    numerical[:, 3],
                    "o-",
                    markersize=3,
                    label="Numerical vy"
                )

                ax.plot(
                    dense_times,
                    dense_exact[:, 2],
                    "--",
                    label="Analytical vx"
                )

                ax.plot(
                    dense_times,
                    dense_exact[:, 3],
                    "--",
                    label="Analytical vy"
                )

                ax.set_xlabel("Time (s)")
                ax.set_ylabel("Velocity (m/s)")
                ax.set_title("Velocity vs Time")
                ax.legend()
                ax.grid(True, alpha=0.3)

                st.pyplot(fig)
                plt.close(fig)

            with sub_tab_x:
                fig, ax = plt.subplots(figsize=(9, 4.5))

                ax.plot(
                    times,
                    numerical[:, 0],
                    "o-",
                    markersize=3,
                    label="Midpoint Method"
                )

                ax.plot(
                    dense_times,
                    dense_exact[:, 0],
                    "--",
                    label="Analytical Solution"
                )

                ax.set_xlabel("Time (s)")
                ax.set_ylabel("Horizontal Position x (m)")
                ax.set_title("Horizontal Position vs Time")
                ax.legend()
                ax.grid(True, alpha=0.3)

                st.pyplot(fig)
                plt.close(fig)

            with sub_tab_y:
                fig, ax = plt.subplots(figsize=(9, 4.5))

                ax.plot(
                    times,
                    numerical[:, 1],
                    "o-",
                    markersize=3,
                    label="Midpoint Method"
                )

                ax.plot(
                    dense_times,
                    dense_exact[:, 1],
                    "--",
                    label="Analytical Solution"
                )

                ax.axhline(
                    end_height,
                    color="gray",
                    linestyle=":",
                    label="End Height"
                )

                ax.set_xlabel("Time (s)")
                ax.set_ylabel("Vertical Position y (m)")
                ax.set_title("Vertical Position vs Time")
                ax.legend()
                ax.grid(True, alpha=0.3)

                st.pyplot(fig)
                plt.close(fig)

        with page_tabs[5]:
            st.header("六、誤差指標與分析")

            mae = np.mean(position_error)
            rmse = np.sqrt(np.mean(position_error**2))
            max_error = np.max(position_error)

            valid_relative = result["relative_error"][
                np.isfinite(result["relative_error"])
            ]

            mean_relative = (
                np.mean(valid_relative) * 100
                if len(valid_relative)
                else np.nan
            )

            max_relative = (
                np.max(valid_relative) * 100
                if len(valid_relative)
                else np.nan
            )

            e1, e2, e3, e4 = st.columns(4)

            e1.metric("最大位置誤差", f"{max_error:.6e} m")
            e2.metric("MAE", f"{mae:.6e} m")
            e3.metric("RMSE", f"{rmse:.6e} m")

            e4.metric(
                "平均相對誤差",
                f"{mean_relative:.6f}%"
                if np.isfinite(mean_relative)
                else "無法計算"
            )

            st.caption(
                f"最大相對誤差：{max_relative:.6f}%"
                if np.isfinite(max_relative)
                else "最大相對誤差：無法計算"
            )

            fig2, ax2 = plt.subplots(figsize=(9, 4.5))

            ax2.plot(
                times,
                position_error,
                "o-",
                markersize=3,
                label="Position Error"
            )

            ax2.plot(
                times,
                result["x_error"],
                "--",
                label="X Error"
            )

            ax2.plot(
                times,
                result["y_error"],
                "--",
                label="Y Error"
            )

            ax2.set_xlabel("Time (s)")
            ax2.set_ylabel("Absolute Error (m)")
            ax2.set_title("Position Error vs Time")
            ax2.legend()
            ax2.grid(True, alpha=0.3)

            st.pyplot(fig2)
            plt.close(fig2)

            fig3, ax3 = plt.subplots(figsize=(9, 4.5))

            ax3.plot(
                times,
                velocity_error,
                "o-",
                markersize=3,
                label="Velocity Error"
            )

            ax3.set_xlabel("Time (s)")
            ax3.set_ylabel("Velocity Error (m/s)")
            ax3.set_title("Velocity Error vs Time")
            ax3.legend()
            ax3.grid(True, alpha=0.3)

            st.pyplot(fig3)
            plt.close(fig3)

        with page_tabs[6]:
            st.header("七、收斂性分析")

            step_sizes = [h, h / 2, h / 4, h / 8]
            convergence_errors = []

            comparison_end = analytic_end * 0.9
            common_times = np.linspace(0, comparison_end, 1001)

            exact_common = analytical_solution(
                common_times, v0, angle, y0, g, k
            )

            for step in step_sizes:
                t_step, y_step, _ = midpoint_method(
                    v0,
                    angle,
                    y0,
                    g,
                    k,
                    step,
                    max(t_max, analytic_end * 1.2),
                    end_height
                )

                numerical_common = interpolate_states(
                    t_step, y_step, common_times
                )

                errors = np.hypot(
                    numerical_common[:, 0] - exact_common[:, 0],
                    numerical_common[:, 1] - exact_common[:, 1]
                )

                convergence_errors.append(np.max(errors))

            convergence_errors = np.asarray(convergence_errors)

            orders = [np.nan]

            for i in range(len(convergence_errors) - 1):
                if (
                    convergence_errors[i] > 0
                    and convergence_errors[i + 1] > 0
                ):
                    orders.append(
                        np.log(
                            convergence_errors[i] /
                            convergence_errors[i + 1]
                        ) / np.log(2)
                    )
                else:
                    orders.append(np.nan)

            fig4, ax4 = plt.subplots(figsize=(9, 4.5))

            ax4.plot(
                step_sizes,
                convergence_errors,
                "o-",
                linewidth=2,
                markersize=7
            )

            ax4.set_xscale("log")
            ax4.set_yscale("log")
            ax4.invert_xaxis()
            ax4.set_xlabel("Step Size h (s)")
            ax4.set_ylabel("Maximum Position Error (m)")
            ax4.set_title("Step Size vs Maximum Position Error")
            ax4.grid(True, which="both", alpha=0.3)

            st.pyplot(fig4)
            plt.close(fig4)

            convergence_table = pd.DataFrame({
                "步長 h (s)": step_sizes,
                "最大位置誤差 (m)": convergence_errors,
                "實驗收斂階數 p": orders,
            })

            st.dataframe(
                convergence_table.style.format({
                    "步長 h (s)": "{:.6f}",
                    "最大位置誤差 (m)": "{:.8e}",
                    "實驗收斂階數 p": "{:.4f}",
                }),
                use_container_width=True
            )

            st.markdown(
                "理論上顯式中點法為二階方法，當步長減半時，"
                "誤差通常約縮小為原來的四分之一，"
                "收斂階數 $p$ 接近 2。"
            )

        with page_tabs[7]:
            st.header("八、數值迭代過程")

            st.dataframe(
                build_iteration_table(v0, angle, y0, g, k, h),
                use_container_width=True,
                hide_index=True
            )

        with page_tabs[8]:
            st.header("九、數值結果資料")

            result_table = pd.DataFrame({
                "時間 (s)": times,
                "中點法 X (m)": numerical[:, 0],
                "中點法 Y (m)": numerical[:, 1],
                "中點法 Vx (m/s)": numerical[:, 2],
                "中點法 Vy (m/s)": numerical[:, 3],
                "解析解 X (m)": exact[:, 0],
                "解析解 Y (m)": exact[:, 1],
                "解析解 Vx (m/s)": exact[:, 2],
                "解析解 Vy (m/s)": exact[:, 3],
                "位置誤差 (m)": position_error,
                "速度誤差 (m/s)": velocity_error,
                "相對位置誤差 (%)": result["relative_error"] * 100,
            })

            st.dataframe(
                result_table.style.format("{:.6f}"),
                use_container_width=True,
                height=420
            )

            csv = result_table.to_csv(index=False).encode("utf-8-sig")

            st.download_button(
                "下載數值結果 CSV",
                data=csv,
                file_name="midpoint_simulation_results.csv",
                mime="text/csv"
            )

    except ValueError as error:
        st.error(str(error))