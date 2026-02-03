#!/bin/bash
# In Terminal Run
# conda activate 2DHeat
# For ten loops Start = 2:36pm Ended ~ 3:10 (30 Min)conda activate 2DHeat
for i in {1..8}
do
   echo "Running simulation iteration: $i"
   python3 Generate_source_data.py $i
done

echo "Batch script finished."