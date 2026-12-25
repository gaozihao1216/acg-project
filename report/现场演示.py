"""在项目中运行 python report/现场演示.py，输入球心相对盒心的高度（米）。"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code" / "tests"))
from test_box_collision import make_world, make_box, make_sphere, advance

def collide(h):
    box = make_box("box", (0.8,)*3, restitution=0.4, friction=0.0)
    ball = make_sphere("ball", 0.15, (-1.,0.,h), (6.,0.,0.), restitution=0.4, friction=0.0)
    world = make_world([box,ball])
    advance(world, 0.2)
    print(f"{h:+.2f} m     {box.angular_velocity[1]:+.4f} rad/s")

if __name__ == "__main__":
    print("无重力、无摩擦，球以 6 m/s 沿 x 轴撞击边长 0.8 m 的自由盒体。")
    print("撞击高度    碰撞后盒子绕 y 轴的角速度")
    for h in (0.,0.30):
        collide(h)
    while True:
        try:
            x=input("再试一个高度（-0.39 到 0.39 米，回车退出） ")
            if not x.strip():break
            h=float(x)
            if not -0.39 <= h <= 0.39:raise ValueError
            collide(h)
        except ValueError:print("请输入范围内的数字。")
        except (EOFError, KeyboardInterrupt):break
