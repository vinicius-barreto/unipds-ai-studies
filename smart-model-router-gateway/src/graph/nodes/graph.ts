import { 
    END, 
    MessagesZodMeta, 
    START, 
    StateGraph 
} from '@langchain/langgraph'
import {withLangGraph} from '@langchain/langgraph/zod'
import { BaseMessage } from 'langchain'
import { z } from 'zod/v3' 

const GraphState = z.object({
    messages: withLangGraph(
        z.custom<BaseMessage[]>(),
        MessagesZodMeta
    ),
    output: z.string(),
    command: z.enum(['upper', 'lower', 'unknown']),
})

export type GraphState = z.infer<typeof GraphState>

export function buildGraph() {
    const workflow = new StateGraph({
        stateSchema: GraphState
    })

    .addNode("identifyIntent", (state: GraphState) => {
        return {
            ...state,
            output: "test"
        }
    })

    .addEdge(START, "identifyIntent")

    .addEdge("identifyIntent", END)

    return workflow.compile()
}

export const graph = buildGraph()