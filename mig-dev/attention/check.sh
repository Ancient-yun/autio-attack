source environment.sh
"${container[@]}" --env CUDA_VISIBLE_DEVICES= "$image" python -u -c "import sys; print(sys.version); import torch; print(torch.__version__); import gh200_video; print('imports ok')" 2>&1 | tail -28
