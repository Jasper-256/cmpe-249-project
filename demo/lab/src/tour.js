import { duration, tourFrame } from './choreography.js';
import { steps, stepAt } from './steps.js';
import narration from './tour.mp3';

const $ = (id) => document.getElementById(id);
const clock = (t) => Math.floor(t / 60) + ':' + String(Math.floor(t % 60)).padStart(2, '0');
const num = (i) => String(i + 1).padStart(2, '0');

export function createTour({ apply, icon }) {
  const audio = new Audio(narration);
  const toggle = $('tourToggle'),
    slider = $('tourTime'),
    mute = $('tourMute');
  let active = false,
    stepping = false,
    driving = false,
    index = -1,
    last = -1,
    started = 0;
  const jump = $('jump');
  steps.forEach(({ label }, i) => jump.add(new Option(num(i) + ' · ' + label, i)));

  function controls() {
    const label = !active ? 'Play narration' : audio.paused ? 'Resume tour' : 'Pause tour';
    toggle.innerHTML =
      icon(audio.paused ? 'spin' : 'pause', 16) +
      '<span>' +
      label +
      '</span>' +
      (!active && index === 0 ? '<small>' + clock(duration) + '</small>' : '');
    toggle.ariaLabel = toggle.title = label;
    $('transport').hidden = !active;
    document.body.classList.toggle('touring', active);
    mute.innerHTML = icon(audio.muted ? 'silent' : 'sound', 17);
    mute.title = mute.ariaLabel = audio.muted ? 'Unmute narration' : 'Mute narration';
    mute.setAttribute('aria-pressed', String(audio.muted));
  }

  function show(t, force = false) {
    const i = stepAt(t);
    const changed = index !== i;
    const pose = tourFrame(t);
    if (changed) {
      index = i;
      jump.value = i;
      $('count').textContent = 'Step ' + num(i) + ' / ' + steps.length;
      $('next').title = steps[i + 1] ? 'Next · ' + steps[i + 1].label : 'Start over';
      $('prev').disabled = !i;
      [...$('tabs').children].forEach((b, k) =>
        b.setAttribute('aria-pressed', k === (pose.chart ? 4 : pose.mode)),
      );
      controls();
    }
    if (active && (!stepping || force)) {
      slider.value = t;
      slider.style.setProperty('--fill', (100 * t) / duration + '%');
      $('tourClock').textContent = clock(t) + ' / ' + clock(duration);
      slider.setAttribute('aria-valuetext', clock(t));
    }
    document.body.dataset.focus = pose.focus;
    apply(pose, force || t < last || t - last > 0.6, changed ? steps[i] : null);
    last = t;
  }

  function frame() {
    if (!driving) return;
    if (!stepping) {
      if (!audio.paused && last !== audio.currentTime) show(audio.currentTime);
    } else {
      const end = (steps[index + 1]?.start ?? duration) - 0.001;
      const t = steps[index].start + (performance.now() - started) / 1000;
      show(Math.min(t, end));
      if (t >= end) driving = stepping = false;
    }
  }

  function go(i) {
    if (i < 0) return;
    if (i >= steps.length) i = 0;
    const start = steps[i].start;
    started = performance.now();
    if (active) audio.currentTime = start;
    // When narration is paused, leave the audio cued while demonstrating this step.
    stepping = !active || audio.paused;
    const { chart } = tourFrame(start);
    driving = !stepping || !chart || chart === 'augmentation';
    show(start, true);
  }

  function pause() {
    driving = stepping = false;
    if (active) audio.pause();
    controls();
  }
  function stop() {
    pause();
    active = false;
    controls();
  }
  function play(restart = false) {
    if (!active || restart) audio.currentTime = restart ? 0 : steps[index].start;
    stepping = false;
    active = driving = true;
    $('audioError').hidden = true;
    show(audio.currentTime, true);
    audio.play().catch((e) => {
      if (e.name === 'AbortError') return;
      stop();
      $('audioError').hidden = false;
    });
    controls();
  }
  function move(delta) {
    go(index + delta);
  }
  $('prev').onclick = () => move(-1);
  $('next').onclick = () => move(1);
  jump.onchange = () => go(+jump.value);
  toggle.onclick = () => (active && !audio.paused ? pause() : play());
  mute.onclick = () => {
    audio.muted = !audio.muted;
    controls();
  };
  $('tourStop').onclick = stop;
  $('tourReplay').onclick = () => play(true);
  slider.max = duration;
  slider.oninput = () => {
    stepping = false;
    driving = !audio.paused;
    audio.currentTime = Number(slider.value);
    show(audio.currentTime, true);
  };
  audio.onended = () => {
    if (index !== steps.length - 1) show(duration, true);
    stop();
  };
  audio.onpause = audio.onplay = controls;
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) pause();
  });
  document.addEventListener(
    'pointerdown',
    (e) => {
      if (e.target.closest('#live,#tourResults,#benchmark,#space,#models,.viewtools,.zoom')) pause();
    },
    true,
  );
  $('space').addEventListener('wheel', pause, { passive: true });
  document.addEventListener(
    'keydown',
    (e) => {
      if (e.altKey || e.ctrlKey || e.metaKey || e.isComposing || e.target.closest('#camName')) return;
      // Take priority over focused buttons, sliders, chapter menus and the audio controls.
      if (e.key === ' ' || e.code === 'Space' || e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
        e.preventDefault();
        e.stopImmediatePropagation();
        if (e.repeat) return;
        if ($('dialog').open) $('dialog').close();
        move(e.key === 'ArrowLeft' ? -1 : 1);
        return;
      }
      if ($('dialog').open) return;
      if (e.key === 'Escape' && active) stop();
      if (e.target.closest('select,input')) {
        if (e.target.closest('#live,#tourResults')) pause();
        return;
      }
      if (
        /^[wasdr=+\-]$/i.test(e.key) ||
        (e.key === 'Enter' && e.target.closest('#live,#tourResults,#benchmark,#models,.viewtools,.zoom'))
      )
        pause();
    },
    true,
  );
  go(0);
  toggle.disabled = false;
  return {
    frame,
    pause,
    move,
    go,
    get driving() {
      return driving;
    },
  };
}
