"""Tables whose columns come from the messages, staged on disk until an episode is committed."""

import itertools
import os

import pyarrow as pa
import pyarrow.parquet as pq

# The column that holds the metadata of the message, one entry for each key.
METADATA_COLUMN = "metadata"


# The index of the one row of a message.
_FIRST = pa.array([0])


class BadMessage(ValueError):
    """A message that cannot be a row of its table."""


_FLOAT32 = {}


def as_float32(type):
    """Return the type with every floating-point value in it as float32."""
    result = _FLOAT32.get(type)
    if result is None:
        if pa.types.is_floating(type):
            result = pa.float32()
        elif pa.types.is_list(type):
            result = pa.list_(as_float32(type.value_type))
        elif pa.types.is_struct(type):
            result = pa.struct([(field.name, as_float32(field.type)) for field in type])
        else:
            result = type
        _FLOAT32[type] = result
    return result


class TableSpool:
    """Collect one row per message, keeping at most one batch of them in memory.

    The columns of a row are ``timestamp`` when one is given, then the fields
    of the message, then ``metadata``, a struct with one entry for every key
    of its metadata. A column or a metadata entry that a row lacks is null in
    that row; one that first appears later is null in the earlier rows. A
    column or a metadata entry whose type changes is an error.

    A staged row is the Arrow data of its message, copied out of it. Rows of
    Python objects would be converted twice, and those of a table with long
    rows are so many objects that collecting garbage stops the process.
    """

    BATCH_ROWS = 512

    def __init__(self, directory, name):
        """Initialize an empty table; the messages supply the columns."""
        self.directory = directory
        self.name = name
        self.fields = {}
        self.metadata_fields = {}
        # Whether the rows have the timestamp column, which is not a field.
        self.timestamped = False
        self.rows = []
        self.timestamps = []
        self.metadata = []
        self.batches = 0
        # The type each message type is stored as, once its columns are checked.
        self._stored = {}
        # The fields kept of each message type, where only some are taken.
        self._kept = {}

    def append(
        self, value, metadata, *, timestamp=None, bare=None, float32=False, only=None
    ):
        """Stage one message as one row.

        The message is one struct; where ``bare`` names a column, an array
        that is not a struct is taken as the one value of that column. With
        ``float32``, the floating-point values of the message are stored as
        float32 whatever the sender's precision; its metadata is not changed.
        With ``only``, the fields of the message that it does not name are
        left out.
        """
        if isinstance(value, pa.StructArray) and len(value) == 1:
            row = value if only is None else self._only(value, only)
        elif bare is not None and not isinstance(value, pa.StructArray):
            row = pa.StructArray.from_arrays(
                [pa.ListArray.from_arrays(pa.array([0, len(value)]), value)], [bare]
            )
        else:
            raise BadMessage(
                f"{self.name} takes one struct per message, got {value.type} "
                f"with {len(value)} rows"
            )
        if timestamp is not None and not self.timestamped:
            self.timestamped = True
            self.fields = {"timestamp": pa.timestamp("ns"), **self.fields}
        if row.type not in self._stored:
            self._stored[row.type] = self._columns(row.type, float32)
        for key, entry in metadata.items():
            self._note_metadata(key, entry)
        # take() copies; a slice would retain the Dora message and prevent the
        # transport allocation being reused.
        self.rows.append(row.take(_FIRST))
        self.timestamps.append(timestamp)
        self.metadata.append(dict(metadata))
        if len(self.rows) >= self.BATCH_ROWS:
            self.flush()

    def _only(self, row, names):
        """Return the message with the fields that ``names`` holds, and no other."""
        kept = self._kept.get(row.type)
        if kept is None:
            kept = self._kept[row.type] = [
                field.name for field in row.type if field.name in names
            ]
            left_out = [field.name for field in row.type if field.name not in names]
            if left_out:
                print(f"{self.name}: not recorded: {', '.join(left_out)}", flush=True)
        if len(kept) == row.type.num_fields:
            return row
        return pa.StructArray.from_arrays(
            [row.field(name) for name in kept], kept, mask=pa.array([False])
        )

    def _columns(self, type, float32):
        """Return the type a message type is stored as, its columns now known."""
        stored = as_float32(type) if float32 else type
        for field in stored:
            if field.name == METADATA_COLUMN or (
                field.name == "timestamp" and self.timestamped
            ):
                raise BadMessage(f"{self.name} gives the column {field.name} twice")
            known = self.fields.get(field.name)
            # A null-typed column carries no type yet (the sender had only None).
            if known is None or pa.types.is_null(known):
                self.fields[field.name] = field.type
            elif field.type != known and not pa.types.is_null(field.type):
                raise BadMessage(
                    f"Column type changed during an episode: {self.name}."
                    f"{field.name} was {known}, got {field.type}"
                )
        return stored

    def _note_metadata(self, key, entry):
        # The first value of an entry gives its type, and flush() refuses a
        # later value of another type.
        known = self.metadata_fields.get(key)
        if known is not None and not pa.types.is_null(known):
            return
        try:
            self.metadata_fields[key] = pa.array([entry]).type
        except pa.ArrowException as error:
            raise BadMessage(
                f"{self.name} cannot hold {METADATA_COLUMN}.{key}: {error}"
            ) from error

    def _schema(self):
        fields = list(self.fields.items())
        if self.metadata_fields:
            fields.append(
                (METADATA_COLUMN, pa.struct(list(self.metadata_fields.items())))
            )
        return pa.schema(fields)

    def flush(self):
        """Write pending rows; retain them if the write fails."""
        if not self.rows:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / f"{self.batches}.parquet"
        temporary = target.with_suffix(".tmp")
        try:
            # Rows of one message type are one run of the batch; write_to()
            # gives a batch the columns it lacks.
            table = pa.concat_tables(
                [
                    pa.Table.from_struct_array(
                        pa.concat_arrays(list(rows)).cast(self._stored[type])
                    )
                    for type, rows in itertools.groupby(self.rows, lambda row: row.type)
                ],
                promote_options="default",
            )
            if self.timestamped:
                table = table.add_column(
                    0, "timestamp", pa.array(self.timestamps, pa.timestamp("ns"))
                )
            if self.metadata_fields:
                table = table.append_column(
                    METADATA_COLUMN,
                    pa.array(
                        self.metadata, pa.struct(list(self.metadata_fields.items()))
                    ),
                )
        except (pa.ArrowException, TypeError) as error:
            raise BadMessage(
                f"Column type changed during an episode: {self.name}: {error}"
            ) from error
        pq.write_table(table, temporary)
        os.replace(temporary, target)
        self.batches += 1
        self.rows.clear()
        self.timestamps.clear()
        self.metadata.clear()

    def write_to(self, output_path):
        """Assemble the table one batch at a time, widened to all it came to hold.

        Staged batches stay until dataset metadata commits, so a failed finish
        can be retried, including after more messages have arrived.
        """
        self.flush()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_suffix(".tmp")
        schema = self._schema()
        empty = schema.empty_table()
        with pq.ParquetWriter(temporary, schema) as writer:
            for index in range(self.batches):
                with pq.ParquetFile(self.directory / f"{index}.parquet") as batch:
                    table = batch.read(use_threads=False)
                if self.metadata_fields:
                    table = self._with_every_metadata_entry(table)
                writer.write_table(
                    pa.concat_tables([empty, table], promote_options="default")
                )
        os.replace(temporary, output_path)

    def _with_every_metadata_entry(self, table):
        """Give the metadata of a batch the entries that later batches added."""
        staged = (
            table[METADATA_COLUMN].combine_chunks()
            if METADATA_COLUMN in table.column_names
            else None
        )
        entries = [
            staged.field(key).cast(type)
            if staged is not None and staged.type.get_field_index(key) >= 0
            else pa.nulls(len(table), type)
            for key, type in self.metadata_fields.items()
        ]
        metadata = pa.StructArray.from_arrays(entries, list(self.metadata_fields))
        if staged is not None:
            table = table.drop_columns(METADATA_COLUMN)
        return table.append_column(METADATA_COLUMN, metadata)
