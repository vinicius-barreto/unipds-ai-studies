import test from 'node:test'
import assert from 'node:assert/strict'
import { createServer } from '../src/graph/server.ts'

test('Command upper transforms message into UPPERCASE', async () => {

    const app = createServer()
    const message = "Make this message UPPER"
    const expected = message.toLocaleUpperCase()

    const response = await app.inject({
        method: 'POST',
        url: '/chat',
        body:{ question: message}
    })
    
    assert.equal(response.statusCode, 200)
    assert.equal(response.body, expected)

})
