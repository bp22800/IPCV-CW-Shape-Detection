Single Image
------------

To use the Viola-Jones detector to detect no-entry signs in given image:
python detect-no-entry-signs.py -name 'path/to/image'

To use the combination of Viola-Jones and Hough circle detector to detect no-entry signs in given image:
python detect-no-entry-signs.py -name 'path/to/image' -hough

To use the combination of Viola-Jones, Hough circle detector and colour-based detector to detect no-entry signs in given image:
python detect-no-entry-signs.py -name 'path/to/image' -colour


Evaluation
----------

Note: For the following, make sure that a directory named "detections" is present in the current working directory, before running the evaluation command.

To do an evaluation of the Viola-Jones object detector (note: requires a 'groundtruth.txt' file in the same directory as program, with the referenced image names being in a 'No_entry' directory with all images ending in '.bmp'):
python detect-no-entry-signs.py -evaluate

To do an evaluation of the combination of the Viola-Jones and Hough circle detector:
python detect-no-entry-signs.py -evaluate -hough

To do an evaluation of the combination of the Viola-Jones, Hough circle detector and colour-based detector:
python detect-no-entry-signs.py -evaluate -colour
