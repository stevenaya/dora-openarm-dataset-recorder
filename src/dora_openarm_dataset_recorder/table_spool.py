"""Row tables whose columns come from the messages, staged like state streams."""

import os

import pyarrow as pa
import pyarrow.parquet as pq


class TableSpool:
    """Collect one struct per message into a table the recorder knows nothing about.

    The columns are exactly the fields of the messages. A field that a message
    lacks is null in that row; a field that first appears later is null in the
    earlier rows. A field whose type changes is an error, as for state streams.
    """

    BATCH_ROWS = 64

    def __init__(self, directory, name):
        """Initialize an empty table; the first message supplies the columns."""
        self.directory = directory
        self.name = name
        self.fields = {}
        self.rows = []
        self.batches = 0

    def append(self, value):
        """Stage one message: a struct array holding exactly one row."""
        if not isinstance(value, pa.StructArray) or len(value) != 1:
            raise ValueError(
                f"Table input {self.name} takes one struct per message, got "
                f"{value.type} with {len(value)} rows"
            )
        for field in value.type:
            known = self.fields.get(field.name)
            # A null-typed field carries no type yet (the sender had only None).
            if known is None or pa.types.is_null(known):
                self.fields[field.name] = field.type
            elif field.type != known and not pa.types.is_null(field.type):
                raise ValueError(
                    f"Column type changed during an episode: {self.name}.{field.name} "
                    f"was {known}, got {field.type}"
                )
        # take() copies into owned buffers; a slice would retain the Dora message
        # and prevent the transport allocation being reused.
        self.rows.append(pa.Table.from_struct_array(value.take(pa.array([0]))))
        if len(self.rows) >= self.BATCH_ROWS:
            self.flush()

    def flush(self):
        """Write pending rows; retain them if the write fails."""
        if not self.rows:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / f"{self.batches}.parquet"
        temporary = target.with_suffix(".tmp")
        pq.write_table(
            pa.concat_tables(self.rows, promote_options="default"), temporary
        )
        os.replace(temporary, target)
        self.batches += 1
        self.rows.clear()

    def write_to(self, output_path):
        """Assemble the table one batch at a time, widened to every column seen.

        Staged batches stay until dataset metadata commits, so a failed finish
        can be retried, including after more messages have arrived.
        """
        self.flush()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_suffix(".tmp")
        schema = pa.schema(list(self.fields.items()))
        empty = schema.empty_table()
        with pq.ParquetWriter(temporary, schema) as writer:
            for index in range(self.batches):
                with pq.ParquetFile(self.directory / f"{index}.parquet") as batch:
                    table = batch.read(use_threads=False)
                writer.write_table(
                    pa.concat_tables([empty, table], promote_options="default")
                )
        os.replace(temporary, output_path)
