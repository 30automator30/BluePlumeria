(() => {
  const video = document.querySelector('.hero-video');
  const button = document.querySelector('.hero-motion');
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

  function updatePreference() {
    if (reducedMotion.matches) {
      video.pause();
      video.classList.remove('is-visible');
      button.hidden = true;
      return;
    }

    video.src ||= video.dataset.src;
    video.play().catch(() => {
      if (!reducedMotion.matches && !video.error) {
        button.textContent = 'Play motion';
        button.hidden = false;
      }
    });
  }

  video.addEventListener('playing', () => {
    if (reducedMotion.matches) return;
    video.classList.add('is-visible');
    button.textContent = 'Pause motion';
    button.hidden = false;
  });

  video.addEventListener('pause', () => {
    button.textContent = 'Play motion';
  });

  video.addEventListener('error', () => {
    video.classList.remove('is-visible');
    button.hidden = true;
  });

  button.addEventListener('click', () => {
    if (video.paused) {
      video.play().catch(() => {});
    } else {
      video.pause();
    }
  });

  reducedMotion.addEventListener('change', updatePreference);
  updatePreference();
})();
