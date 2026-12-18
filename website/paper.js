(() => {
  const nav = document.querySelector('aside')
  const links = [...nav.querySelectorAll('a')]
  const sections = links.map(link => document.querySelector(link.hash))
  let current
  function update() {
    const offset = parseInt(getComputedStyle(document.documentElement).scrollPaddingTop) + 16
    let index = sections.findLastIndex(section => section.getBoundingClientRect().top <= offset)
    if (window.scrollY + innerHeight >= document.documentElement.scrollHeight - 2) index = sections.length - 1
    const active = links[Math.max(0, index)]
    if (current === active) return
    current?.removeAttribute('aria-current')
    active.setAttribute('aria-current', 'location')
    if (nav.scrollWidth > nav.clientWidth)
      nav.scrollLeft = active.offsetLeft - (nav.clientWidth - active.offsetWidth) / 2
    current = active
  }
  function openTarget() {
    const target = document.getElementById(location.hash.slice(1))
    const panel = target?.closest('details')
    if (panel && !panel.open) {
      panel.open = true
      target.scrollIntoView()
    }
    update()
  }
  window.addEventListener('hashchange', openTarget)
  window.addEventListener('scroll', update, {passive:true})
  window.addEventListener('resize', update)
  document.addEventListener('toggle', update, true)
  openTarget()
  let closed
  window.addEventListener('beforeprint', () => {
    closed = [...document.querySelectorAll('article details:not([open])')]
    closed.forEach(el => el.open = true)
  })
  window.addEventListener('afterprint', () => closed?.forEach(el => el.open = false))
})()
