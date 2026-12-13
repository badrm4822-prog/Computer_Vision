# PageLab

This is the website package. It contains four example scans, five DIBCO samples and the saved measurements. Use the full project folder to run the notebook on all 103 pages.

## Deploy once

1. Create a new GitHub repository with a main branch. Use GitHub Desktop to clone it.
2. Copy the contents of this folder into the repository root. Include .github/workflows/publish.yml. Check that PageLab.ipynb and requirements.txt are at the top level.
3. Commit and push to main. Open Actions in GitHub. Wait for Build Streamlit from notebook to finish.
4. Open https://share.streamlit.io and select Create app. Connect GitHub. Select the repository, branch streamlit and main file app.py. Choose Python 3.12 in Advanced settings.
5. Click Deploy. Open Share and check viewer access. Test the URL in a private browser window before sharing.

The workflow needs permission to write to the streamlit branch. Use a new repository and leave that branch for generated files only. The workflow runs on pushes to main. It copies the notebook cells tagged app in order and adds the startup call. It does not execute notebook outputs.

## Update

Keep the app tags when editing shared functions. Replace PageLab.ipynb on main and push. Check the Actions tab. The streamlit branch updates when the exported code or data changes. Notebook-only examples do not change the web app.

If the workflow file was skipped by browser upload, use Add file, Create new file on GitHub. Enter .github/workflows/publish.yml and paste the included YAML. Commit to main. If Actions is disabled or branch writes are blocked, ask the repository owner to enable the workflow.

Source scans come from https://archive.org/details/alicesadventures1901carr and https://archive.org/details/aliceinwonderlan00gersrich. DIBCO samples come from https://users.iit.demokritos.gr/~bgat/DIBCO2009/benchmark/.
