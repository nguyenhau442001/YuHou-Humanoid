# One-command entry points over the locked Python environment (pyproject.toml + uv.lock). ROS 2 builds: Dockerfile.
#   make setup    create .venv exactly from uv.lock
#   make test     the review checks of AGENTS.md 1.1.4 that need no ROS (pytest, flake8, docs) + sim self-checks
#   make demo     YuHou copies the recorded "wave" take; writes demo_wave.mp4 (no camera needed)
#   make benchmark  tracking RMSE, cost of transport, push survived -> docs/engineering/benchmark/
#   make parallel-sim  env-steps/s of N parallel twins, MuJoCo CPU and Genesis GPU -> docs/engineering/benchmark/
#   make sim2sim  the YuHou gait in MuJoCo and in Drake, nominal and with Drake's friction and mass changed
RUN = uv run --locked
SIM = software/ai/sim/mujoco

.PHONY: setup test demo sim2sim benchmark parallel-sim
setup:
	uv sync --locked

test:
	$(RUN) python -m pytest software/ros2/src/humanoid_control/test/ software/ros2/src/humanoid_perception/test/ -q
	$(RUN) python -m flake8 . --max-line-length=120 --exclude=build,install,log,__pycache__,.git,.mac,.venv \
		--extend-ignore=W503
	$(RUN) python docs/engineering/gen_docs.py --check
	$(RUN) python scripts/check_readme.py
	$(RUN) python software/ai/sim/pinocchio/check_pinocchio.py

demo:
	$(RUN) python $(SIM)/yuhou_webcam.py --replay wave --headless --out demo_wave.mp4

sim2sim:
	$(RUN) --group sim2sim python software/ai/sim/sim2sim_yuhou.py
	$(RUN) --group sim2sim python software/ai/sim/sim2sim_yuhou.py --friction 0.5 --mass 1.2

benchmark:
	$(RUN) python software/ai/sim/benchmark_yuhou.py

parallel-sim:
	$(RUN) --with genesis-world python software/ai/sim/parallel_sim_yuhou.py --genesis
