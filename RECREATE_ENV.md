# Recreate `r2_gaussian`

These files were captured from the installed `r2_gaussian` environment on 29 October 2026. They live with this project so the project can be resumed after deleting the old Conda environment. Existing project setup files are left intact.

Open PowerShell in this project folder, then run:

```powershell
& 'C:\Users\Mushfiq\miniconda3\python.exe' -m conda env create -f .\environment.recreate.yml
& 'C:\Users\Mushfiq\miniconda3\envs\r2_gaussian\python.exe' -m pip install -r .\requirements.recreate.txt
& 'C:\Users\Mushfiq\miniconda3\envs\r2_gaussian\python.exe' -m pip check
```

The environment name must be free before running the first command. `environment.recreate.yml` installs Conda packages; `requirements.recreate.txt` installs pip packages and any included local wheels. The wheels are Windows x64 binaries for the Python version specified in the Conda recipe. External packages still require internet access. Project code, datasets, models, and notebooks are not inside these environment files.
The existing `r2_gaussian` environment already reports OpenCV/NumPy and Torch/Torchaudio dependency conflicts in `pip check`. This snapshot preserves its package inventory rather than changing those versions.


## Local fix to the simple-knn submodule

`r2_gaussian/submodules/simple-knn` needs `#include <float.h>` to compile on Windows (MSVC). The upstream submodule does not have it, so the change is kept as a patch. After cloning, apply it before building simple-knn from source:

```powershell
git -C r2_gaussian/submodules/simple-knn apply ../../../patches/simple-knn-float-h.patch
```

The prebuilt `simple_knn` wheel in this folder already includes the fix.
