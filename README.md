# lemon-counter

Counts lemons in tree photos using classical image processing, with no
machine learning. One script works on all images; every threshold can be
changed from the command line.

Pipeline: Gaussian blur -> HSV + G/R colour mask -> morphology ->
distance transform -> marker-controlled watershed -> contour filtering.

pip install opencv-python numpy scipy scikit-image
python lemon_counter.py lemon_tree*.jpg --out results --save-steps

Results on 4 test images (manual counts are approximate):
5 / 18 / 12 / 107 lemons -> counted 4 / 17 / 9 / 90
