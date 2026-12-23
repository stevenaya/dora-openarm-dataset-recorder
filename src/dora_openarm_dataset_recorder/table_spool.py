"""Tables whose columns come from the messages, staged on disk until an episode is committed."""

import os

import pyarrow as pa
import pyarrow.parquet as pq

# Before the name of every column that holds a metadata entry of the message.
METADATA_PREFIX = "meta_"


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
    of the message, then one ``meta_<key>`` column for every entry of its
    metadata. A column that a row lacks is null in that row; a column that
    first appears later is null in the earlier rows. A column whose type
    changes is an error.
    """

    BATCH_ROWS = 512

    def __init__(self, directory, name):
        """Initialize an empty table; the messages supply the columns."""
        self.directory = directory
        self.name = name
        self.fields = {}
        self.rows = []
        self.batches = 0

    def append(self, value, metadata, *, timestamp=None, bare=None, float32=False):
        """Stage one message as one row.

        The message is one struct; where ``bare`` names a column, an array
        that is not a struct is taken as the one value of that column. With
        ``float32``, the floating-point values of the message are stored as
        float32 whatever the sender's precision; its metadata is not changed.
        """
        narrow = as_float32 if float32 else (lambda type: type)
        row = {}
        if timestamp is not None:
            self._add(row, "timestamp", timestamp, pa.timestamp("ns"))
        # as_py() and to_pylist() copy; an Arrow slice would retain the Dora
        # message and prevent the transport allocation being reused.
        if isinstance(value, pa.StructArray) and len(value) == 1:
            entries = value[0].as_py()
            for field in value.type:
                self._add(row, field.name, entries[field.name], narrow(field.type))
        elif bare is not None and not isinstance(value, pa.StructArray):
            self._add(row, bare, value.to_pylist(), narrow(pa.list_(value.type)))
        else:
            raise BadMessage(
                f"{self.name} takes one struct per message, got {value.type} "
                f"with {len(value)} rows"
            )
        for key, entry in metadata.items():
            self._add(row, f"{METADATA_PREFIX}{key}", entry)
        self.rows.append(row)
        if len(self.rows) >= self.BATCH_ROWS:
            self.flush()

    def _add(self, row, name, entry, type=None):
        if name in row:
            raise BadMessage(f"{self.name} gives the column {name} twice")
        row[name] = entry
        known = self.fields.get(name)
        # A null-typed column carries no type yet (the sender had only None).
        untyped = known is None or pa.types.is_null(known)
        if type is None:
            # A metadata entry: its first value gives the type of its column,
            # and flush() refuses a later value of another type.
            if not untyped:
                return
            try:
                type = pa.array([entry]).type
            except pa.ArrowException as error:
                raise BadMessage(
                    f"{self.name} metadata cannot be the column {name}: {error}"
                ) from error
        if untyped:
            self.fields[name] = type
        elif type != known and not pa.types.is_null(type):
            raise BadMessage(
                f"Column type changed during an episode: {self.name}.{name} "
                f"was {known}, got {type}"
            )

    def flush(self):
        """Write pending rows; retain them if the write fails."""
        if not self.rows:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / f"{self.batches}.parquet"
        temporary = target.with_suffix(".tmp")
        schema = pa.schema(list(self.fields.items()))
        try:
            table = pa.Table.from_pylist(self.rows, schema=schema)
        except (pa.ArrowException, TypeError) as error:
            raise BadMessage(
                f"Column type changed during an episode: {self.name}: {error}"
            ) from error
        pq.write_table(table, temporary)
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
