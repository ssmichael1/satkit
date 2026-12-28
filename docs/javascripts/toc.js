// Follow Material's active heading, including after instant navigation.
// Only enhance the right sidebar. The mobile drawer has its own navigation.
document$.subscribe(() => {
  const toc = document.querySelector(".md-sidebar--secondary [data-md-component=toc]");
  if (!toc || toc.querySelector(".toc-toggle")) return;

  const groups = [];
  for (const section of toc.querySelectorAll("li > nav")) {
    const item = section.parentElement;
    const link = item.querySelector(":scope > a");
    if (!link) continue;

    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "toc-toggle";
    toggle.setAttribute("aria-label", "Subsections of " + link.textContent.trim());
    toggle.setAttribute("aria-expanded", "false");
    toggle.addEventListener("click", () => {
      toggle.setAttribute("aria-expanded", toggle.getAttribute("aria-expanded") !== "true");
    });
    item.classList.add("toc-group");
    section.before(toggle);
    groups.push({ item, toggle, active: false });
  }

  // Preserve manual choices until the reader enters or leaves that group.
  const follow = () => {
    const current = toc.querySelector(".md-nav__link--active");
    for (const group of groups) {
      const active = group.item.contains(current);
      if (group.active === active) continue;
      group.active = active;
      group.toggle.setAttribute("aria-expanded", active);
    }
  };
  follow();
  new MutationObserver(follow).observe(toc, { subtree: true, attributeFilter: ["class"] });
});
