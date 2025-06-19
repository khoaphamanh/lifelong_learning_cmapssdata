#!/bin/bash

# Submit the first job
job_ids=($(sbatch --parsable run_cv_1.sh))
echo "First job ID: ${job_ids[0]}"

# Loop through the remaining jobs
for i in {1..2}
do
    # Submit the job with dependency on the previous job, and store the job ID in the array
    job_ids+=($(sbatch --parsable --dependency=afterany:${job_ids[$i-1]} run_cv_1.sh))
    echo "Job ${i} ID: ${job_ids[$i]}"
done 


# Submit the first job
job_ids=($(sbatch --parsable run_cv_2.sh))
echo "First job ID: ${job_ids[0]}"

# Loop through the remaining jobs
for i in {1..2}
do
    # Submit the job with dependency on the previous job, and store the job ID in the array
    job_ids+=($(sbatch --parsable --dependency=afterany:${job_ids[$i-1]} run_cv_2.sh))
    echo "Job ${i} ID: ${job_ids[$i]}"
done 


# Submit the first job
job_ids=($(sbatch --parsable run_cv_3.sh))
echo "First job ID: ${job_ids[0]}"

# Loop through the remaining jobs
for i in {1..2}
do
    # Submit the job with dependency on the previous job, and store the job ID in the array
    job_ids+=($(sbatch --parsable --dependency=afterany:${job_ids[$i-1]} run_cv_3.sh))
    echo "Job ${i} ID: ${job_ids[$i]}"
done 


# Submit the first job
job_ids=($(sbatch --parsable run_cv_4.sh))
echo "First job ID: ${job_ids[0]}"

# Loop through the remaining jobs
for i in {1..2}
do
    # Submit the job with dependency on the previous job, and store the job ID in the array
    job_ids+=($(sbatch --parsable --dependency=afterany:${job_ids[$i-1]} run_cv_4.sh))
    echo "Job ${i} ID: ${job_ids[$i]}"
done 