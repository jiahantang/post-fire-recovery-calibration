from common import *

f, a = canvas(w=7)
d = data("phase4_attention")
a.bar(d.month, d.weight, width=0.76, color=C["A2"])
a.set(
    xticks=[-36, -30, -24, -18, -12, -6, 0, 6],
    xlabel="Month relative to fire",
    ylabel="Mean attention weight",
)
a.set_title("A2 · final-layer CLS attention, descriptive only", loc="left")
grid(a)
save(f, "S4")
