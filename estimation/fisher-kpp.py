import numpy as np
import json as rick
from tsme.model_estimation.model import Model
from tsme.utils.visualization import animate

with open("tsme_examples/data/DDEs/FisherKPP.json", "r") as file:
    data = rick.load(file)

sol = np.array(data["sol"])
time = np.array(data["time"])
domain = data["domain"]

mod = Model(sol, time, phys_domain=domain, delay=1)
mod.init_library(3, 4)

custom_terms = ["u_d[0]", "u[0]*u_d[0]", "u[0]*u[0]*u_d[0]"] + [f"self.diff.d_dx(u_d[0], {i})" for i in range(1, 5)]

mod.add_library_terms(custom_terms)
mod.print_library()

mod.init_simulator()

space = {"type": "uniform", "bounds": [0.001, 1.0], "delay": {"type": "uniform", "bounds": [0.001, 2.0]}}
mod.optimize_sigma(backend="hyperopt", with_delay=True, max_evals=10, space=space)

mod.print_library_to_file("tsme_examples/data/estimates/FisherKPP.txt", append_delay=True)
mod.print_library_to_file("tsme_examples/data/estimates/FisherKPP_latex.txt", append_delay=True, latex=True)

sol_est = mod.simulator.simulate_delay_model(time)
animate(sol_est, time=time, savepath="tsme_examples/diagrams/FisherKPP_estimated.mp4")

with open(f"tsme_examples/data/estimates/FisherKPP.json", "w") as file:
    dic = {"sol": sol_est.tolist(), "time": time.tolist(), "domain": mod.domain}
    rick.dump(dic, file)
