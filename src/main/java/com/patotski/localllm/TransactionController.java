package com.patotski.localllm;

import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RestController;
import reactor.core.publisher.Flux;

@RestController
public class TransactionController {

    private final TransactionCategorizer categorizer;

    public TransactionController(TransactionCategorizer categorizer) {
        this.categorizer = categorizer;
    }

    @PostMapping("/categorize")
    public CategorizedTransaction categorize(@RequestBody String statementLine) {
        return categorizer.categorize(statementLine);
    }

    @PostMapping(value = "/explain", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public Flux<String> explain(@RequestBody String statementLine) {
        return categorizer.explainStreaming(statementLine);
    }
}
