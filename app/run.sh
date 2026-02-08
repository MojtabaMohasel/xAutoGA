#!/bin/bash
#SBATCH --account=priority-coreypew # priority account to use
#SBATCH --job-name=AREM-test-1      # job name
#SBATCH --partition=gpupriority         # queue partition to run the job in
#SBATCH --nodes=1                       # number of nodes to allocate
#SBATCH --ntasks-per-node=1             # number of descrete tasks - keep at one except for MPI
#SBATCH --cpus-per-task=8               # number of cores to allocate - do not allocate more than 16 cores per GPU
#SBATCH --gpus-per-task=1               # number of GPUs to allocate - all GPUs are currently A40 model
#SBATCH --mem=128000                     # 2000 MB of Memory allocated - do not allocate more than 128000 MB mem per GPU
#SBATCH --time=2-10:00:00               # Maximum job run time (d-hh:mm:ss)
#SBATCH --output=AREM1job-%j.out    # standard output file (%j = jobid)
#SBATCH --error=AREM1job-%j.err     # standard error file



module unload EarthSci/Python/3.9.15-Mamba

module load TensorFlow/2.15.1-foss-2023a-CUDA-12.1.1


pip install typeguard
pip install keras-tuner  > /dev/null
pip install numpy==1.26.4
python main_app.py
