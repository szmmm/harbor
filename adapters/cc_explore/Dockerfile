# The cached H20 ddb-explore image contains Playwright, Chromium and pdftoppm.
ARG DDB_IMAGE=hb__49b866ee8e20edfb9d5a5986b8560f33:latest
FROM ${DDB_IMAGE}
RUN npm install --global @anthropic-ai/claude-code@2.1.332 && claude --version
RUN pip install --no-cache-dir 'mcp==1.26.0'
