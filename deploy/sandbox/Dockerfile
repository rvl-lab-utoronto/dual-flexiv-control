FROM python:3.12-slim-bookworm AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTHONPATH=/opt/dfc DFC_SKILLS_DIR=/inputs/skills
WORKDIR /opt/dfc
COPY deploy/sandbox/requirements.txt /requirements.txt
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 g++ \
    && pip install --no-cache-dir -r /requirements.txt \
    && apt-get purge -y --auto-remove g++ && rm -rf /var/lib/apt/lists/*
# The calibrated planner uses the static camera mesh for both arms.
RUN pip install --no-cache-dir trimesh==4.12.2
# Headless contact simulation in disposable offline workers. Project previews with OpenCV.
ENV MUJOCO_GL=disable
RUN pip install --no-cache-dir mujoco==3.10.0
FROM base AS compiled
COPY src/dual_flexiv_control ./dual_flexiv_control
COPY clients/dfc_policy_client/src/dfc_policy_client ./dfc_policy_client
COPY clients/dfc_skill_server/src/dfc_skill_server ./dfc_skill_server
# Extract only approved API snippets before stripping the source files. The
# source index directory is masked in the inspection workspace. Skills arrive at launch.
COPY deploy/sandbox/build_api_sources.py /tmp/build_api_sources.py
RUN python /tmp/build_api_sources.py
RUN python -m compileall -q -b . && find . -type f -name '*.py' -delete
# Hydra checks for this package marker by filename.
RUN touch dual_flexiv_control/conf/__init__.py
FROM base
COPY --from=compiled /opt/dfc/ /opt/dfc/
USER 65534:65534
ENTRYPOINT ["python", "-m", "dfc_skill_server.worker"]
