export async function events(body, receive) {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  try {
    while (true) {
      const chunk = await reader.read()
      buffer += decoder.decode(chunk.value, {stream: !chunk.done})
      let split
      while ((split = /\r?\n\r?\n/.exec(buffer))) {
        const block = buffer.slice(0, split.index)
        buffer = buffer.slice(split.index + split[0].length)
        const type = block.match(/^event: *(\w+)/m)?.[1]
        if (!type) continue
        const data = JSON.parse(block.match(/^data: *(.*)/m)[1])
        if (type === 'error') throw Error(data.message)
        if (type === 'done') return data
        receive(type, data)
      }
      if (chunk.done) throw Error('The stream ended early. Please try again.')
    }
  } finally {
    reader.cancel().catch(() => {})
  }
}

export async function request(name, body, signal, receive) {
  const response = await fetch('/lab/' + name, {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body), signal
  })
  if (receive && response.headers.get('content-type')?.includes('text/event-stream')) {
    return events(response.body, receive)
  }
  const data = await response.json().catch(() => null)
  if (data?.error) throw Error(data.error)
  if (!response.ok || !data || receive) throw Error('The lab could not finish this request. Please try again.')
  return data
}
