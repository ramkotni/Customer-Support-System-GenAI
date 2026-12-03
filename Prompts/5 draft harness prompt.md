 now that phase two implementation is in progress, let's try to draft the thoughts for the agent, and then we would build a high-level architecture. Then, what are things that are needed in the agent? We'll start trying to craft that. The main purpose of this exercise is to create a document that drafts all our needs, okay? 

From the backend, what we would be getting to our AI layer is primarily the user question, and we would also be getting, if needed, the conversation ID.
Now, what we need to do is, as you know, an agent is a model plus a harness. In this agent, whatever we are trying to build, our focus should be on building this harness. I want to build this harness as part of modeling. Right now, I want to build an LLM proxy. See here: I don't want to choose one model here. Primarily, users will have a say on what models they want to choose, and from the frontend and from the backend, we would get what model the user is requesting.

This model layer, whatever we want, I want it to be like a gateway. If the user selects Sonnet, I want to pass this question to the Sonnet model. If the user selects GPT, I want to pass this question to GPT. This model layer in the agent is equal to model plus harness. This model layer, I want it to be multi. I want support to provide, to take, or to have multiple providers. This just has to be like a gateway. Whatever the user selects, we want to send that to that specific model. That's about the model.

Let's talk about the harness route. This has to be the key element inside this. The first thing is the system prompt. Inside the harness, I want the system prompt. I want you to craft a system prompt, as you know, because we are building this for the customer support agent.
The system prompt has to have all the things, like:
- objective
- tone
- what the guidelines are
- what the escalation rules are
- all this stuff

In my system prompt, I want my tone to be formal, addressing that it knows its limitations or knows what the in-scope things are that it has to address. Guidelines and rules have all those things in my system prompt.
Whenever we are building a system prompt, the system prompt is being passed for every LLM call. Make sure that you build the system prompt with, let's say, < 0.5% of the entire context window. Make sure you have as many fewer tokens as you can, but don't try to compromise on the number of tokens that you are passing.

That's the first step in the harness. The second step is building the tools. This is the key aspect because, as you know, in the harness, we would be passing all the tool schemas, or tool definition, tool name, tool description, and all this information every call.
I want you to look into the API prioritization document that we have created in the docs folder. It lets you know what APIs are there, and we need to create the tools for all those APIs. Primarily, I want you to prioritize building tools on that. It is suggesting you build 12 tools. Make sure you validate it and then create the 12 tools or 13 tools that are needed, and build the tool inventory as well, such that we can give this tool inventory in every LLM call. That is the second aspect.

In the above, I talked about one set of tools, which is taking the APIs and converting the tools. I need to talk about the second set of tools, which is the RAG tool now.

I need to build a retrieval tool and then attach that retrieval to the agent as well, such that whenever the agent needs this information or whenever the agent needs any policy information, it can go and retrieve the relevant information from the vector database.

For that, I want you to have a code build such that we can do the ingestion pipeline, which runs once, and then store that information into the vector database. We also need to create a tool, which is called the retrieval tool, such that whenever the agent needs that, it can send the question and then retrieve the relevant information about that question as well. This is one set of tools that we also need to build. 

Okay, the third thing is to build the loop. Fundamentally, inside the harness, the third most important thing is the loop. I want you to build the loop: the loop exit criteria.
Loop exit criteria:

- We would follow a React framework here, where we would have reasoning, act, and observe. This has to happen in a loop. Whatever the user question is, we would send this user question into this framework. It uses the harness, and then we would take and call the LLM regularly from the model provider.
- Whenever the task is done, whenever the LLM feels the task is done, that is where we would exit the loop.
- The limit as well. Let's say if the LLM is in a loop and it is looping for much time, and it is going, let's say, in an infinite loop, we don't want to do that. I only want, at this point in time, to iterate 10 times. If this loop is going beyond 10 times, I want to break at that point in time and say that I'm not going to go further. Then give some nice message to the user saying that something went wrong inside the agent, but my max looping limit here is 10.


Okay, now the most important part is chat history. Considering within the conversation, whenever the user is asking a question, I want to add chat history into the current context as well as part of the harness.

Whenever we are getting the details from the API layer to the agentic layer, I not only want the inputs as query and some other details, like the model selected and all this stuff. In addition to those details from the API layer, I also want to pass the conversation history to the harness, such that we can add this chat history into the context window whenever the LLM is taking some decisions or the agent is taking some decisions. 


Once we have the chat history in place, the next one that comes to my mind is to have context engineering in place. Whenever we tend to add chat history and tool calls, we might encounter the context window spillover, or we might reach max tokens for the context window.
Let's try to build a compass framework in the context engineering. Primarily, I want to invoke this context engineering or compress framework in two scenarios:
1. Whenever chat history, if we are reaching, let's say, the upper limit of n turns within a conversation, if the user is in the 6th conversation or 6th turn, I don't want to pass the last 6 turns as it is. Instead, I want to invoke the Compass framework. I want to summarize what happened in the last 5 calls, last n calls, and then pass only the summary of what happened.
2. The condition is pretty clear: if Y turns are greater than the upper limit, then the question is, what is the upper limit? Let's have the upper limit as 5 for now. If the user is in the 6th, I won't do anything. If the user is in the 7th conversation, I would take the last, let's say, 5 or 6, and then I would summarize it, and then I would pass the information.
That's about complex compress, the Compass framework in the context engineering aspect.

Sorry, I forgot to mention the second thing: within the loop, if you are calling, let's say, 10 tools, these 10 tool results might also accumulate in the entire context window. If, let's say, the tools' total tokens are reaching a certain limit, we can also call the compress framework.

What do I mean by tools' max limit? We can give a dedicated 20% to the tool schema and tool results in the entire context window. If the context window for both is exceeding, let's say greater than 20%, let's not change anything in tool name, description, or tool inventory. We can take tool results in the previous turns, summarize that, and then pass the summarized information in the upcoming results. This is a place where we can also use the Compass framework. 

In terms of memory, I don't think we would be needing long-term memory as part of Harris. Let's scope it out. Let's put it as out of scope for now.

In short-term memory, you can have a scratch pad for each and every question that you are getting, or for each and every task that you are getting for the agent. We can maintain a scratch pad that contains all the temporary decisions that the agent is making.

At this point in time, because this is not being productionalized, I want every decision that the agent is making and that harness is giving to be recorded as something called decision log.md, such that after an agent run, I can see what's going on.

Inside this decision log.md, you can have a request, a request name, and then the decisions that are made under that, and the decisions that are taken for that run. You can have an ID as well, with the date, such that in the future, for a purpose, I can see what decisions are made during this agentic run. 

Let's not implement anything. If you have any questions in this harness, let me know what the questions are. Let's keep the harness very simple. Let's build the draft plan. If I say okay with the draft plan, you can go and start implementing this.

For implementing this, we want to use the Langchain framework, and we want to build this entire harness. No implementation for now. Just look into this and then create a draft framework.

If you fundamentally think something is missing, just try to look into the priority level. If it is very, very, very, very importantly needed, I can attach that. If not, ignore them and then just create the draft plan such that we can start implementing phase 3 as well.
Show less