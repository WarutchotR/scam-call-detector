// Overview page: highlight the nav link of the section in view.
document.addEventListener('DOMContentLoaded', () => {
    const links = new Map(
        [...document.querySelectorAll('.nav a[href^="#"]')].map((a) => [a.getAttribute('href').slice(1), a])
    );
    if (!links.size || !('IntersectionObserver' in window)) return;

    const observer = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
            if (!entry.isIntersecting) return;
            links.forEach((a) => a.classList.remove('active'));
            const link = links.get(entry.target.id);
            if (link) link.classList.add('active');
        });
    }, { rootMargin: '-40% 0px -55% 0px' });

    links.forEach((_, id) => {
        const section = document.getElementById(id);
        if (section) observer.observe(section);
    });
});
