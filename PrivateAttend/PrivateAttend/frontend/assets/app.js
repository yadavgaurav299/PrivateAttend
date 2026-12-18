const tokenInput = document.querySelector("#access-token");
const accessError = document.querySelector("#access-error");
const indicator = document.querySelector("#connection-indicator");
const connectionLabel = document.querySelector("#connection-label");
const dialog = document.querySelector("#camera-dialog");
const video = document.querySelector("#camera-video");
const overlay = document.querySelector("#camera-overlay");
const overlayContext = overlay.getContext("2d");
const frameCanvas = document.createElement("canvas");
const frameContext = frameCanvas.getContext("2d");
const scannerId = globalThis.crypto?.randomUUID?.() || `${Date.now().toString(36)}${Math.random().toString(36).slice(2)}`;
const welcomeScreen = document.querySelector("#welcome-screen");
const appShell = document.querySelector("#app-shell");
let stream = null;
let data = null;
let cameraMode = null;
let cameraState = null;
let scanTimer = null;
let scanInFlight = false;
let verifyTimer = null;
let verifyInFlight = false;
let enrollTimer = null;
let enrollInFlight = false;
let enrollPauseUntil = 0;
let toastTimer = null;

tokenInput.value = localStorage.getItem("privateattend-token") || "";

document.querySelector("#enter-app").addEventListener("click", () => {
  if (welcomeScreen.classList.contains("leaving")) return;
  appShell.classList.remove("hidden");
  appShell.classList.add("entering");
  welcomeScreen.classList.add("leaving");
  window.setTimeout(() => {
    welcomeScreen.classList.add("hidden");
    appShell.classList.remove("entering");
    document.querySelector("#access-token").focus({ preventScroll: true });
  }, 780);
});

async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  headers.set("X-PrivateAttend-Token", localStorage.getItem("privateattend-token") || "");
  if (options.body && !(options.body instanceof FormData)) {
    headers.set("Content-Type", "application/json");
  }
  const response = await fetch(path, { ...options, headers });
  const result = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(result.error || `Request failed (${response.status}).`);
  }
  return result;
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  })[char]);
}

function showToast(message, isError = false) {
  const toast = document.querySelector("#toast");
  toast.textContent = message;
  toast.className = `toast visible${isError ? " error" : ""}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { toast.className = "toast"; }, 3500);
}

function setConnected(connected) {
  indicator.classList.toggle("online", connected);
  connectionLabel.textContent = connected ? "Connected to host laptop" : "Disconnected";
}

async function connect() {
  accessError.textContent = "";
  localStorage.setItem("privateattend-token", tokenInput.value.trim());
  try {
    await loadDashboard();
    setConnected(true);
  } catch (error) {
    localStorage.removeItem("privateattend-token");
    setConnected(false);
    accessError.textContent = error.message;
  }
}

document.querySelector("#access-form").addEventListener("submit", (event) => {
  event.preventDefault();
  connect();
});

document.querySelector("#token-visibility").addEventListener("click", (event) => {
  const button = event.currentTarget;
  const show = tokenInput.type === "password";
  tokenInput.type = show ? "text" : "password";
  button.textContent = show ? "Hide" : "Show";
  button.setAttribute("aria-label", `${show ? "Hide" : "Show"} access token`);
});

document.querySelector("#disconnect-button").addEventListener("click", () => {
  localStorage.removeItem("privateattend-token");
  tokenInput.value = "";
  accessError.textContent = "";
  setConnected(false);
  document.querySelector("#disconnect-button").classList.add("hidden");
  document.querySelector("#access-token").focus();
  showToast("Disconnected from host laptop.");
});

document.querySelector("#refresh-dashboard").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  button.disabled = true;
  try {
    await loadDashboard();
    showToast("Dashboard refreshed.");
  } catch (error) {
    setConnected(false);
    showToast(error.message, true);
  } finally {
    button.disabled = false;
  }
});

document.querySelectorAll("[data-open-tab]").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelector(`.tab[data-tab="${button.dataset.openTab}"]`).click();
  });
});

for (const [inputId, rerender] of [
  ["student-search", renderStudentsTable],
  ["professor-search", renderProfessorsTable],
  ["attendance-search", renderAttendanceTable]
]) {
  document.querySelector(`#${inputId}`).addEventListener("input", rerender);
}

document.querySelector("#export-attendance").addEventListener("click", exportAttendance);

document.querySelectorAll(".tab").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll(".tab, .tab-content").forEach((element) => element.classList.remove("active"));
    button.classList.add("active");
    document.querySelector(`#${button.dataset.tab}`).classList.add("active");
  });
});

document.querySelector("#show-student-form").addEventListener("click", () => {
  document.querySelector("#student-form").classList.toggle("hidden");
});
document.querySelector("#show-professor-form").addEventListener("click", () => {
  document.querySelector("#professor-form").classList.toggle("hidden");
});
document.querySelectorAll(".cancel-form").forEach((button) => {
  button.addEventListener("click", () => button.closest("form").classList.add("hidden"));
});

document.querySelector("#student-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!cameraAvailable()) return;
  const fields = Object.fromEntries(new FormData(event.currentTarget));
  try {
    cameraState = await api("/api/enrollments", {
      method: "POST",
      body: JSON.stringify({ ...fields, type: "student" })
    });
    cameraMode = "enroll";
    cameraState.type = "student";
    await openCamera("Enroll student", cameraState.prompt, "Pause capturing");
    if (stream) startAutoEnroll();
  } catch (error) {
    showToast(error.message, true);
  }
});

document.querySelector("#professor-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!cameraAvailable()) return;
  const fields = Object.fromEntries(new FormData(event.currentTarget));
  try {
    cameraState = await api("/api/enrollments", {
      method: "POST",
      body: JSON.stringify({ ...fields, type: "professor" })
    });
    cameraMode = "enroll";
    cameraState.type = "professor";
    await openCamera("Enroll professor", cameraState.prompt, "Pause capturing");
    if (stream) startAutoEnroll();
  } catch (error) {
    showToast(error.message, true);
  }
});

document.querySelector("#class-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!cameraAvailable()) return;
  const fields = Object.fromEntries(new FormData(event.currentTarget));
  try {
    cameraState = await api("/api/classes/start", {
      method: "POST",
      body: JSON.stringify(fields)
    });
    cameraMode = "verify";
    cameraState.hits = 0;
    await openCamera("Verify professor", `Professor: ${cameraState.professor_name}. ${cameraState.message}`, "Pause verification");
    if (stream) startAutoVerify();
  } catch (error) {
    showToast(error.message, true);
  }
});

async function openCamera(title, prompt, actionText) {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
    video.srcObject = stream;
    await video.play();
    cameraMode = cameraMode || "enroll";
    document.querySelector("#camera-title").textContent = title;
    document.querySelector("#camera-prompt").textContent = prompt || "";
    document.querySelector("#camera-status").textContent = "";
    document.querySelector("#camera-action").textContent = actionText;
    document.querySelector("#camera-action").disabled = false;
    if (!dialog.open) dialog.showModal();
  } catch (error) {
    stopCamera();
    showToast(`Could not access camera: ${error.message}`, true);
  }
}

function cameraAvailable() {
  if (window.isSecureContext && navigator.mediaDevices?.getUserMedia) return true;
  showToast("Camera needs HTTPS on other devices. Configure a trusted TLS certificate on the host laptop.", true);
  return false;
}

function stopCamera() {
  clearInterval(enrollTimer);
  enrollTimer = null;
  clearInterval(verifyTimer);
  verifyTimer = null;
  if (scanTimer) {
    clearInterval(scanTimer);
    scanTimer = null;
  }
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
  video.srcObject = null;
  overlayContext.clearRect(0, 0, overlay.width, overlay.height);
  document.querySelector("#capture-progress-bar").style.width = "0%";
  if (dialog.open) dialog.close();
}

function updateCaptureProgress(captured, total) {
  const percentage = total ? Math.min(100, Math.round((captured / total) * 100)) : 0;
  document.querySelector("#capture-progress-bar").style.width = `${percentage}%`;
}

document.querySelector("#camera-close").addEventListener("click", stopCamera);
document.querySelector("#camera-cancel").addEventListener("click", stopCamera);
dialog.addEventListener("cancel", (event) => {
  event.preventDefault();
  stopCamera();
});
document.querySelector("#camera-action").addEventListener("click", async () => {
  if (cameraMode === "enroll") toggleAutoEnroll();
  else if (cameraMode === "verify") toggleAutoVerify();
  else if (cameraMode === "scan") toggleScanner();
});

function captureFrame() {
  const width = video.videoWidth;
  const height = video.videoHeight;
  if (!width || !height) throw new Error("Camera is not ready yet.");
  frameCanvas.width = width;
  frameCanvas.height = height;
  frameContext.drawImage(video, 0, 0, width, height);
  return frameCanvas.toDataURL("image/jpeg", 0.92);
}

function startAutoEnroll() {
  clearInterval(enrollTimer);
  enrollPauseUntil = Date.now() + 1500;
  enrollTimer = setInterval(captureEnrollment, 700);
  document.querySelector("#camera-action").textContent = "Pause capturing";
}

function toggleAutoEnroll() {
  if (enrollTimer) {
    clearInterval(enrollTimer);
    enrollTimer = null;
    document.querySelector("#camera-action").textContent = "Resume capturing";
    document.querySelector("#camera-status").textContent = "Capturing paused.";
  } else {
    startAutoEnroll();
  }
}

async function captureEnrollment() {
  if (enrollInFlight || !stream || cameraMode !== "enroll" || Date.now() < enrollPauseUntil) return;
  enrollInFlight = true;
  try {
    const result = await api(`/api/enrollments/${cameraState.session_id}/capture`, {
      method: "POST",
      body: JSON.stringify({ image: captureFrame() })
    });
    document.querySelector("#camera-status").textContent = result.message;
    updateCaptureProgress(result.captured || result.total, result.total);
    if (result.complete) {
      const type = cameraState.type;
      stopCamera();
      document.querySelector(`#${type}-form`).reset();
      document.querySelector(`#${type}-form`).classList.add("hidden");
      showToast(result.message);
      await loadDashboard();
    } else {
      cameraState.prompt = result.prompt;
      document.querySelector("#camera-prompt").textContent = `Next: ${result.prompt} • ${result.captured}/${result.total}`;
      enrollPauseUntil = Date.now() + 2000;
    }
  } catch (error) {
    document.querySelector("#camera-status").textContent = error.message;
    if (/expired|not found/i.test(error.message)) {
      stopCamera();
      showToast(error.message, true);
    }
  } finally {
    enrollInFlight = false;
  }
}

function startAutoVerify() {
  clearInterval(verifyTimer);
  verifyTimer = setInterval(verifyProfessor, 700);
  document.querySelector("#camera-action").textContent = "Pause verification";
  verifyProfessor();
}

function toggleAutoVerify() {
  if (verifyTimer) {
    clearInterval(verifyTimer);
    verifyTimer = null;
    document.querySelector("#camera-action").textContent = "Resume verification";
    document.querySelector("#camera-status").textContent = "Verification paused.";
  } else {
    startAutoVerify();
  }
}

async function verifyProfessor() {
  if (verifyInFlight || !stream || cameraMode !== "verify") return;
  verifyInFlight = true;
  try {
    const result = await api("/api/classes/verify", {
      method: "POST",
      body: JSON.stringify({ challenge_id: cameraState.challenge_id, image: captureFrame() })
    });
    document.querySelector("#camera-status").textContent =
      `${result.message || "Professor verified."}${result.score === undefined ? "" : ` Similarity ${result.score}.`}`;
    if (result.verified) {
      cameraState = { active_class: result.class };
      stopCamera();
      showToast(`Class ${result.class.course} is active.`);
      await loadDashboard();
    }
  } catch (error) {
    document.querySelector("#camera-status").textContent = error.message;
    if (/expired|not found/i.test(error.message)) {
      stopCamera();
      showToast(error.message, true);
    }
  } finally {
    verifyInFlight = false;
  }
}

function toggleScanner() {
  if (scanTimer) {
    clearInterval(scanTimer);
    scanTimer = null;
    document.querySelector("#camera-action").textContent = "Resume scanning";
    document.querySelector("#camera-status").textContent = "Scanning paused.";
    return;
  }
  document.querySelector("#camera-action").textContent = "Pause scanning";
  document.querySelector("#camera-status").textContent = "Scanning frames from this device.";
  scanTimer = setInterval(scanFrame, 800);
  scanFrame();
}

async function scanFrame() {
  if (!cameraState?.active_class || !stream || scanInFlight) return;
  scanInFlight = true;
  try {
    const result = await api("/api/attendance/scan", {
      method: "POST",
      body: JSON.stringify({
        class_id: cameraState.active_class.class_id,
        scanner_id: scannerId,
        image: captureFrame()
      })
    });
    drawFaces(result.faces);
    if (result.marked.length) {
      showToast(`Attendance marked: ${result.marked.map((item) => item.name).join(", ")}`);
      await loadDashboard();
    }
  } catch (error) {
    document.querySelector("#camera-status").textContent = error.message;
    if (error.message.includes("no longer active")) {
      stopCamera();
      await loadDashboard();
    }
  } finally {
    scanInFlight = false;
  }
}

function drawFaces(faces) {
  if (!video.videoWidth || !video.videoHeight) return;
  overlay.width = video.videoWidth;
  overlay.height = video.videoHeight;
  overlayContext.clearRect(0, 0, overlay.width, overlay.height);
  overlayContext.font = "bold 20px Segoe UI, sans-serif";
  for (const face of faces) {
    const [x1, y1, x2, y2] = face.bbox;
    const color = face.recognized ? "#20d391" : "#ff5964";
    overlayContext.strokeStyle = color;
    overlayContext.lineWidth = 4;
    overlayContext.strokeRect(x1, y1, x2 - x1, y2 - y1);
    overlayContext.fillStyle = color;
    overlayContext.fillText(`${face.label} ${face.score}`, x1, Math.max(22, y1 - 8));
  }
  document.querySelector("#camera-status").textContent =
    faces.length ? `${faces.length} face(s) detected.` : "No faces detected.";
}

function table(headers, rows, emptyText) {
  if (!rows.length) return `<div class="empty-state">${escapeHtml(emptyText)}</div>`;
  return `<div class="table-wrap"><table><thead><tr>${headers.map((item) => `<th>${escapeHtml(item)}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
}

async function deleteStudent(id, name) {
  if (!confirm(`Delete ${name} and their saved face templates?`)) return;
  try {
    const result = await api(`/api/students/${encodeURIComponent(id)}`, { method: "DELETE" });
    showToast(result.message);
    await loadDashboard();
  } catch (error) {
    showToast(error.message, true);
  }
}

async function closeClass(id) {
  if (!confirm("Close this attendance session?")) return;
  try {
    const result = await api(`/api/classes/${id}/close`, { method: "POST", body: "{}" });
    if (scanTimer) toggleScanner();
    stopCamera();
    showToast(result.message);
    await loadDashboard();
  } catch (error) {
    showToast(error.message, true);
  }
}

function renderDashboard() {
  const students = Object.entries(data.students);
  const professors = Object.entries(data.professors);
  document.querySelector("#student-count").textContent = students.length;
  document.querySelector("#professor-count").textContent = professors.length;
  document.querySelector("#class-count").textContent = data.classes.length;
  document.querySelector("#attendance-count").textContent = data.attendance.length;

  const pill = document.querySelector("#storage-pill");
  pill.textContent = data.storage === "supabase" ? "☁️ Supabase" : "💾 Local files";
  pill.classList.toggle("cloud", data.storage === "supabase");

  renderStudentsTable();
  renderProfessorsTable();
  document.querySelector("#professor-select").innerHTML =
    `<option value="">Select a professor</option>${professors.map(([id, professor]) => `<option value="${escapeHtml(id)}">${escapeHtml(professor.name)} (${escapeHtml(id)})</option>`).join("")}`;

  const activeClass = data.active_class;
  const activeCard = document.querySelector("#active-class-card");
  const attendanceControls = document.querySelector("#attendance-controls");
  if (activeClass) {
    const activeText = `<div><strong>${escapeHtml(activeClass.course)}</strong><span>Class ${escapeHtml(activeClass.class_id)} • ${escapeHtml(data.professors[activeClass.professor_id]?.name || activeClass.professor_id)} • ${escapeHtml(activeClass.date)}</span></div>`;
    activeCard.innerHTML = `<div class="active-session">${activeText}<button class="button danger" data-close-class="${activeClass.class_id}">Close class</button></div>`;
    attendanceControls.innerHTML = `<div class="active-session">${activeText}<button id="join-attendance" class="button primary">Join camera attendance</button></div><p class="form-hint">This device's camera frames are processed by the host laptop. Attendance requires ${Number(data.required_frames || 5)} consecutive recognized frames per student.</p>`;
    document.querySelector("#join-attendance").addEventListener("click", async () => {
      cameraState = { active_class: activeClass };
      cameraMode = "scan";
      await openCamera("Live attendance", `Class ${activeClass.course} • scanning on this device`, "Start scanning");
    });
    document.querySelectorAll("[data-close-class]").forEach((button) => button.addEventListener("click", () => closeClass(Number(button.dataset.closeClass))));
  } else {
    activeCard.textContent = "No active class.";
    attendanceControls.innerHTML = `<div class="empty-state">No active class. A professor must start a class first.</div>`;
  }

  renderAttendanceTable();
  const classRows = [...data.classes].reverse().map((item) => `<tr><td>${escapeHtml(item.class_id)}</td><td>${escapeHtml(item.course)}</td><td>${escapeHtml(data.professors[item.professor_id]?.name || item.professor_id)}</td><td>${escapeHtml(item.date)}</td><td><span class="badge${item.status === "active" ? "" : " closed"}">${escapeHtml(item.status)}</span></td></tr>`);
  document.querySelector("#classes-table").innerHTML = table(
    ["Class", "Course", "Professor", "Date", "Status"],
    classRows,
    "No classes started yet."
  );
  document.querySelector("#recent-attendance").innerHTML = table(
    ["Student", "Course", "Date/time"],
    [...data.attendance].slice(-5).reverse().map((entry) => `<tr><td>${escapeHtml(entry.name)} (${escapeHtml(entry.roll_no)})</td><td>${escapeHtml(entry.course)}</td><td>${escapeHtml(entry.timestamp || "")}</td></tr>`),
    "No attendance activity yet."
  );
  document.querySelector("#disconnect-button").classList.toggle("hidden", !localStorage.getItem("privateattend-token"));
}

function searchTerm(inputId) {
  return document.querySelector(`#${inputId}`).value.trim().toLocaleLowerCase();
}

function renderStudentsTable() {
  if (!data) return;
  const students = Object.entries(data.students);
  const query = searchTerm("student-search");
  const filtered = students.filter(([id, student]) =>
    `${id} ${student.name} ${student.department}`.toLocaleLowerCase().includes(query)
  );
  document.querySelector("#student-list-count").textContent =
    query ? `${filtered.length} of ${students.length} students` : `${students.length} student${students.length === 1 ? "" : "s"}`;
  document.querySelector("#students-table").innerHTML = table(
    ["Roll number", "Student", "Department", "Action"],
    filtered.map(([id, student]) => `<tr><td><span class="id-chip">${escapeHtml(id)}</span></td><td><span class="person-cell"><span class="avatar">${escapeHtml(student.name.slice(0, 1).toUpperCase())}</span><strong>${escapeHtml(student.name)}</strong></span></td><td>${escapeHtml(student.department)}</td><td><button class="button danger" data-delete-student="${escapeHtml(id)}" data-student-name="${escapeHtml(student.name)}">Delete</button></td></tr>`),
    query ? "No students match this search." : "No students enrolled."
  );
  document.querySelectorAll("[data-delete-student]").forEach((button) => {
    button.addEventListener("click", () => deleteStudent(button.dataset.deleteStudent, button.dataset.studentName));
  });
}

function renderProfessorsTable() {
  if (!data) return;
  const professors = Object.entries(data.professors);
  const query = searchTerm("professor-search");
  const filtered = professors.filter(([id, professor]) =>
    `${id} ${professor.name}`.toLocaleLowerCase().includes(query)
  );
  document.querySelector("#professor-list-count").textContent =
    query ? `${filtered.length} of ${professors.length} professors` : `${professors.length} professor${professors.length === 1 ? "" : "s"}`;
  document.querySelector("#professors-table").innerHTML = table(
    ["Professor ID", "Professor"],
    filtered.map(([id, professor]) => `<tr><td><span class="id-chip">${escapeHtml(id)}</span></td><td><span class="person-cell"><span class="avatar violet">${escapeHtml(professor.name.slice(0, 1).toUpperCase())}</span><strong>${escapeHtml(professor.name)}</strong></span></td></tr>`),
    query ? "No professors match this search." : "No professors enrolled."
  );
}

function renderAttendanceTable() {
  if (!data) return;
  const records = [...data.attendance].reverse();
  const query = searchTerm("attendance-search");
  const filtered = records.filter((entry) =>
    `${entry.timestamp || ""} ${entry.class_id || ""} ${entry.course || ""} ${entry.roll_no || ""} ${entry.name || ""}`
      .toLocaleLowerCase().includes(query)
  );
  document.querySelector("#attendance-list-count").textContent =
    query ? `${filtered.length} of ${records.length} records` : `${records.length} record${records.length === 1 ? "" : "s"}`;
  document.querySelector("#attendance-table").innerHTML = table(
    ["Time", "Class", "Course", "Roll number", "Student", "Score"],
    filtered.map((entry) => `<tr><td>${escapeHtml(entry.timestamp || "")}</td><td>${escapeHtml(entry.class_id)}</td><td>${escapeHtml(entry.course)}</td><td><span class="id-chip">${escapeHtml(entry.roll_no)}</span></td><td>${escapeHtml(entry.name)}</td><td>${entry.score === undefined ? "—" : Number(entry.score).toFixed(3)}</td></tr>`),
    query ? "No attendance records match this search." : "No attendance records yet."
  );
}

function exportAttendance() {
  if (!data?.attendance?.length) {
    showToast("There are no attendance records to export.", true);
    return;
  }
  const headers = ["timestamp", "class_id", "course", "professor_id", "roll_no", "name", "department", "score"];
  const quote = (value) => `"${String(value ?? "").replaceAll('"', '""')}"`;
  const rows = [headers, ...data.attendance.map((entry) => headers.map((key) => entry[key] ?? ""))];
  const csv = rows.map((row) => row.map(quote).join(",")).join("\r\n");
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  link.download = `privateattend-${new Date().toISOString().slice(0, 10)}.csv`;
  link.click();
  URL.revokeObjectURL(link.href);
}

async function loadDashboard() {
  data = await api("/api/dashboard");
  renderDashboard();
  setConnected(true);
}

if (tokenInput.value) connect();
