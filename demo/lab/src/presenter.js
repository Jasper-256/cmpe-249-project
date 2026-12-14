// This opt-in preview has no recorder, audio capture, analytics, or upload endpoint.
export function presenter(open) {
  const button = document.querySelector('#camera');
  const box = document.querySelector('#presenter');
  const video = box.querySelector('video');
  const name = box.querySelector('strong');
  const dialog = document.querySelector('dialog');
  let pending = false;
  function stop() {
    video.srcObject?.getTracks().forEach((track) => track.stop());
    video.srcObject = null;
    box.hidden = true;
    document.body.classList.remove('camera-on');
    button.setAttribute('aria-pressed', 'false');
    button.title = button.ariaLabel = 'Presenter camera';
  }
  button.onclick = () => {
    if (video.srcObject) {
      stop();
      return;
    }
    if (pending) return;
    open(
      'Presenter camera',
      `<p>Show your face and full name while presenting. Drag the preview to move it. Click the camera icon again to turn it off.</p>
   <p>This local preview uses your camera only. Record your screen and microphone separately.</p>
   <form id="camForm"><label>Full name<input id="camName" autocomplete="name" placeholder="Your full name" maxlength="55" required></label>
   <button type="submit">Enable camera</button></form><p id="camError" role="alert"></p>`,
    );
    const form = document.querySelector('#camForm');
    const field = document.querySelector('#camName');
    field.value = name.textContent;
    field.focus();
    form.onsubmit = async (e) => {
      e.preventDefault();
      const value = field.value.trim();
      if (!value || pending) {
        field.focus();
        return;
      }
      const submit = form.querySelector('button');
      submit.disabled = true;
      submit.textContent = 'Waiting for camera…';
      pending = true;
      let cancelled = false;
      const cancel = () => {
        cancelled = true;
      };
      dialog.addEventListener('close', cancel, { once: true });
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'user' },
          audio: false,
        });
        if (cancelled || !dialog.open || !form.isConnected) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        stream.getVideoTracks()[0].onended = stop;
        name.textContent = value;
        video.srcObject = stream;
        await video.play();
        if (cancelled) {
          stop();
          return;
        }
        box.hidden = false;
        document.body.classList.add('camera-on');
        button.setAttribute('aria-pressed', 'true');
        button.title = button.ariaLabel = 'Turn off camera';
        dialog.close();
      } catch {
        stop();
        if (form.isConnected)
          document.querySelector('#camError').textContent =
            'Camera unavailable. Check browser permissions and camera access, or add a webcam source in your screen recorder.';
      } finally {
        dialog.removeEventListener('close', cancel);
        pending = false;
        submit.disabled = false;
        submit.textContent = 'Enable camera';
      }
    };
  };
  let offset = null;
  box.onpointerdown = (e) => {
    const rect = box.getBoundingClientRect();
    offset = [e.clientX - rect.left, e.clientY - rect.top];
    box.setPointerCapture(e.pointerId);
  };
  box.onpointermove = (e) => {
    if (!offset) return;
    const r = box.parentElement.getBoundingClientRect();
    box.style.left =
      Math.max(0, Math.min(r.width - box.offsetWidth, e.clientX - r.left - offset[0])) + 'px';
    box.style.top =
      Math.max(0, Math.min(r.height - box.offsetHeight, e.clientY - r.top - offset[1])) + 'px';
  };
  box.onlostpointercapture = () => {
    offset = null;
  };
  window.addEventListener('resize', () => {
    box.style.left = box.style.top = '';
  });
  window.addEventListener('pagehide', stop);
}
