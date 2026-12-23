(function () {
  var input = document.getElementById("imagefile");
  var zone = document.getElementById("dropzone");
  var idle = document.getElementById("drop-idle");
  var chosen = document.getElementById("drop-chosen");
  var preview = document.getElementById("chosen-preview");
  var nameEl = document.getElementById("chosen-name");
  var metaEl = document.getElementById("chosen-meta");
  var form = document.getElementById("upload-form");
  var btn = document.getElementById("analyse-btn");
  var busy = document.getElementById("busy");

  function showFile(file) {
    nameEl.textContent = file.name;
    metaEl.textContent = (file.size / 1024 / 1024).toFixed(2) + " MB";
    idle.hidden = true;
    chosen.hidden = false;
    preview.hidden = true;
    if (/^image\/(jpeg|png|bmp|webp|gif)$/.test(file.type)) {
      preview.src = URL.createObjectURL(file);
      preview.hidden = false;
    }
  }

  input.addEventListener("change", function () {
    if (input.files.length) showFile(input.files[0]);
  });

  ["dragenter", "dragover"].forEach(function (ev) {
    zone.addEventListener(ev, function (e) { e.preventDefault(); zone.classList.add("drag"); });
  });
  ["dragleave", "drop"].forEach(function (ev) {
    zone.addEventListener(ev, function (e) { e.preventDefault(); zone.classList.remove("drag"); });
  });
  zone.addEventListener("drop", function (e) {
    if (e.dataTransfer.files.length) {
      input.files = e.dataTransfer.files;
      showFile(input.files[0]);
    }
  });

  form.addEventListener("submit", function () {
    btn.disabled = true;
    busy.hidden = false;
  });

  var result = document.getElementById("result");
  if (result) result.scrollIntoView({ behavior: "smooth", block: "start" });
})();
