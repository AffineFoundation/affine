// Round 289, in file order. One group per prompt, one reward per attempt.
// Only embed the reward bits so visitors don't have to load the 29 MB batch.
const rewards = `11100111 11100110 00110 11111100 01111100 01011011 10111 01111001 11101 11001 11010
11011110 01101 11111001 111100 11011 111100 10101101 11110111 1011000 00100110 0011111
10110 10011111 01001 11110010 01011 11001111 11111101 01010011 11100 00011000 10010
01100010 01111100 11011 011111 111001 11111010 10101 11101111 11111101 00001111 011111
10111 10011100 10111 11110 01110111 11110 10111 11011 11001110 10000011 01011 01100
01110 11110 11011110 001011 10011 11101 10111 01100 01111001 10100 11100111 10001 11011
10101111 00011 1110001 0110101 11111001 11110011 01101111 11110 00110111 11001101 011100
11110101 01011111 01101 10101111 0100110 101111 11111011 01110 00101 11001100 01111101
01100 011011 10100`.split(/\s+/)
const plot = document.getElementById('attempts')
rewards.forEach((group, i) => {
  Array.from(group).forEach((reward, j) => {
    const dot = document.createElementNS(plot.namespaceURI, 'circle')
    dot.setAttribute('cx', 5 + (i % 47) * 10)
    dot.setAttribute('cy', 75 + Math.floor(i / 47) * 100 - j * 10)
    dot.setAttribute('r', 3.6)
    dot.setAttribute('fill', reward === '1' ? 'var(--green)' : '#bbb')
    plot.append(dot)
  })
})

const video = document.querySelector('.builds video')
const toggle = document.getElementById('playback')
let paused = matchMedia('(prefers-reduced-motion: reduce)').matches
const play = () => video.play().catch(() => { toggle.textContent = 'Play demos' })
toggle.hidden = false
toggle.onclick = () => {
  paused = !video.paused
  if (paused) video.pause()
  else play()
}
video.onplaying = () => { toggle.textContent = 'Pause demos' }
video.onpause = () => { toggle.textContent = 'Play demos' }
new IntersectionObserver(([entry]) => {
  if (!entry.isIntersecting) video.pause()
  else if (!paused) play()
}).observe(video)
