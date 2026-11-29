"""Exercise the bundled canvas in headless Chromium when it is installed."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


REPORT = Path(__file__).resolve().parents[1] / "docs/examples/pytorch-unet.html"
CHROMIUM = shutil.which("chromium") or shutil.which("google-chrome")


@unittest.skipUnless(CHROMIUM, "Chromium unavailable")
class CanvasSectionTests(unittest.TestCase):
    def test_recorded_unet_sections_and_inspector(self):
        driver = """
<script>
const graph = document.querySelector("#graph");
function checkCanvas() {
  if (!graph.querySelector(".vertex")) return;
  observer.disconnect();
  const names = Array.from(graph.querySelectorAll(".section-label"), el => el.textContent);
  const layers = graph.querySelectorAll(".vertex").length;
  graph.querySelector('[data-layer-id="concat1"]').dispatchEvent(new MouseEvent("click"));
  document.querySelector("#backward").click();
  document.querySelector("#dock-toggle").click();
  const result = {
    names, layers, routes: graph.querySelectorAll("path.edge").length,
    gradients: graph.querySelectorAll("path.gradient").length,
    floatingPlotHidden: document.querySelector("#plot-anchor").hidden
  };
  const output = document.createElement("output");
  output.id = "canvas-result";
  output.textContent = JSON.stringify(result);
  document.body.append(output);
}
const observer = new MutationObserver(checkCanvas);
observer.observe(graph, {childList: true, subtree: true});
checkCanvas();
</script>
"""
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp, "canvas.html")
            report.write_text(REPORT.read_text().replace("</body>", driver + "</body>"))
            run = subprocess.run(
                [CHROMIUM, "--headless", "--disable-gpu", "--no-sandbox",
                 "--user-data-dir=" + str(Path(tmp, "profile")), "--virtual-time-budget=3000",
                 "--dump-dom", report.as_uri()],
                capture_output=True, check=True, timeout=30, text=True,
            )
        match = re.search(r'<output id="canvas-result">(.*?)</output>', run.stdout)
        self.assertIsNotNone(match, "The recorded graph did not finish rendering")
        result = json.loads(match[1])
        self.assertEqual(result["names"], ["Input", "Encoder 1", "Encoder 2", "Bottleneck",
                                           "Decoder 2", "Decoder 1", "Output"])
        self.assertEqual((result["layers"], result["routes"]), (28, 29))
        self.assertGreater(result["gradients"], 0)
        self.assertTrue(result["floatingPlotHidden"])
