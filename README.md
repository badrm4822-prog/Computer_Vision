# PageLab | Streamlit update

For the existing Computer_Vision repository, copy these files into the root of main. Merge raw with the current raw directory. Keep the existing .github/workflows/publish.yml. Do not edit the generated branch.

1. Upload the contents of this folder, including PageLab.ipynb, to main. Do not upload the ZIP or an extra parent directory.
2. Commit. Check Build Streamlit from notebook under Actions.
3. Open the existing Streamlit link once the build succeeds. The deployment should point to streamlit and app.py. Reload the page if necessary.

This small update expects the existing DIBCO2009 directory, scores.csv, errors.csv, packages.txt, requirements.txt and workflow. Use the full study folder for Jupyter. The GitHub branch holds a sample gallery, while the study folder has all scans.

Use Upload to select a photo or Camera to take one. The first frame of an animated or multipage image is used. When a file is selected, it replaces the sample. Remove it to return to the gallery. Select Extract text and scroll to the editable results. The image and both texts can be saved. Uploaded images are sent to the running app for processing. This app does not write uploads to disk.

The four camera images come from Matt Zucker, https://github.com/mzucker/page_dewarp/tree/master/example_input . See raw/LICENSE.txt. Scans come from https://archive.org/details/alicesadventures1901carr and https://archive.org/details/aliceinwonderlan00gersrich. Ink masks come from https://users.iit.demokritos.gr/~bgat/DIBCO2009/benchmark/.
